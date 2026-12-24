"""Upload sealed capture segments to S3-compatible object storage.

Works against AWS S3 and any store that speaks its API (MinIO, Cloudflare R2,
Ceph). Every put is create-only (``If-None-Match: *``): a segment key is unique
to its bytes (a fresh random segment id per file), so a 412 on a retry means an
earlier attempt landed and is success, never a conflict. A segment up to 64 MiB
is one ``PutObject`` streamed from its file; a larger one (a segment holding
one very large record) is a multipart upload of 8 MiB parts read one at a
time, so memory stays at one part per upload thread.

Credentials are optional settings; without them boto3's default chain applies
(environment variables, shared config, workload identity).
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal

import boto3
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import ClientError
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from exp.runtime.capture.segments.framing import DEFAULT_SEGMENT_FORMAT

SINGLE_PUT_MAX_BYTES: Final = 64 * 1024 * 1024
PART_BYTES: Final = 8 * 1024 * 1024

BUCKET_ENV: Final = "EXP_CAPTURE_S3_BUCKET"
REGION_ENV: Final = "EXP_CAPTURE_S3_REGION"
ENDPOINT_ENV: Final = "EXP_CAPTURE_S3_ENDPOINT_URL"
ACCESS_KEY_ID_ENV: Final = "EXP_CAPTURE_S3_ACCESS_KEY_ID"
SECRET_ACCESS_KEY_ENV: Final = "EXP_CAPTURE_S3_SECRET_ACCESS_KEY"
SESSION_TOKEN_ENV: Final = "EXP_CAPTURE_S3_SESSION_TOKEN"
SSE_ENV: Final = "EXP_CAPTURE_S3_SSE"
KMS_KEY_ID_ENV: Final = "EXP_CAPTURE_S3_KMS_KEY_ID"

type SseMode = Literal["aws:kms", "AES256", "bucket-default"]
_SSE_MODES: Final = ("aws:kms", "AES256", "bucket-default")


class S3SegmentStorageSettings(BaseModel):
    """Where segments go and how the store is reached.

    Attributes:
        bucket: The destination bucket.
        region: The store's region (any value for a store that ignores it).
        endpoint_url: The S3-compatible endpoint; None for AWS S3. A custom
            endpoint is addressed by path, which MinIO and most stores need.
        access_key_id: Static credentials, with ``secret_access_key``; None
            uses boto3's default credential chain.
        secret_access_key: The secret half of the static credentials.
        session_token: A temporary credentials' session token.
        sse: ``aws:kms`` (SSE-KMS under ``kms_key_id``), ``AES256`` (the store's
            own key) or ``bucket-default`` (send no header; the bucket's
            default encryption applies).
        kms_key_id: The KMS key for ``aws:kms``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    bucket: str = Field(min_length=3, max_length=63)
    region: str = Field(default="us-east-1", min_length=1)
    endpoint_url: str | None = None
    access_key_id: str | None = Field(default=None, min_length=1)
    secret_access_key: SecretStr | None = None
    session_token: SecretStr | None = None
    sse: SseMode = "bucket-default"
    kms_key_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> S3SegmentStorageSettings:
        """Static credentials come as a pair; SSE-KMS needs its key."""
        if (self.access_key_id is None) != (self.secret_access_key is None):
            msg = "access_key_id and secret_access_key must be set together"
            raise ValueError(msg)
        if self.sse == "aws:kms" and self.kms_key_id is None:
            msg = "sse 'aws:kms' needs kms_key_id"
            raise ValueError(msg)
        return self

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> S3SegmentStorageSettings:
        """Read the ``EXP_CAPTURE_S3_*`` variables.

        Raises:
            ValueError: The bucket is unset, the SSE mode is unknown, or the
                settings are inconsistent.
        """

        def read(name: str) -> str | None:
            """Treat blank storage settings as absent after trimming whitespace."""
            return environ.get(name, "").strip() or None

        bucket = read(BUCKET_ENV)
        if bucket is None:
            msg = f"capture segment storage is not configured: {BUCKET_ENV} must be set"
            raise ValueError(msg)
        sse = read(SSE_ENV) or "bucket-default"
        if sse not in _SSE_MODES:
            msg = f"{SSE_ENV} must be one of {', '.join(_SSE_MODES)}, got {sse!r}"
            raise ValueError(msg)
        secret = read(SECRET_ACCESS_KEY_ENV)
        token = read(SESSION_TOKEN_ENV)
        return cls.model_validate(
            {
                "bucket": bucket,
                "region": read(REGION_ENV) or "us-east-1",
                "endpoint_url": read(ENDPOINT_ENV),
                "access_key_id": read(ACCESS_KEY_ID_ENV),
                "secret_access_key": None if secret is None else SecretStr(secret),
                "session_token": None if token is None else SecretStr(token),
                "sse": sse,
                "kms_key_id": read(KMS_KEY_ID_ENV),
            }
        )


def sse_arguments(mode: SseMode, *, kms_key_id: str | None) -> dict[str, object]:
    """The PutObject / CreateMultipartUpload arguments of one SSE mode."""
    match mode:
        case "aws:kms":
            return {
                "ServerSideEncryption": "aws:kms",
                "SSEKMSKeyId": kms_key_id,
                "BucketKeyEnabled": True,
            }
        case "AES256":
            return {"ServerSideEncryption": "AES256"}
        case "bucket-default":
            return {}


def s3_client(settings: S3SegmentStorageSettings, *, max_pool_connections: int) -> BaseClient:
    """An S3 client for ``settings``, safe to share across upload threads.

    Standard retries (3 attempts) absorb throttling and brief 5xx, leaving an
    outage to the writer's retry; 5 s fails a dead endpoint fast and 60 s
    covers an 8 MiB part on a slow link. ``max_pool_connections`` should match
    the threads that upload at once.
    """
    credentials: dict[str, str] = {}
    if settings.access_key_id is not None and settings.secret_access_key is not None:
        credentials["aws_access_key_id"] = settings.access_key_id
        credentials["aws_secret_access_key"] = settings.secret_access_key.get_secret_value()
        if settings.session_token is not None:
            credentials["aws_session_token"] = settings.session_token.get_secret_value()
    return boto3.session.Session().client(
        "s3",
        region_name=settings.region,
        endpoint_url=settings.endpoint_url,
        config=Config(
            retries={"mode": "standard", "max_attempts": 3},
            connect_timeout=5,
            read_timeout=60,
            max_pool_connections=max_pool_connections,
            s3={"addressing_style": "path" if settings.endpoint_url else "auto"},
        ),
        **credentials,
    )


def _precondition_failed(error: ClientError) -> bool:
    """The store's answer to a create-only write whose key already exists.

    Only 412 ``PreconditionFailed`` says the object exists. A 409
    ``ConditionalRequestConflict`` is a conflicting concurrent operation that
    may have left no object, so it is a failure the writer retries.
    """
    code = error.response.get("Error", {}).get("Code")
    status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    if code == "ConditionalRequestConflict" or status == 409:
        return False
    return code == "PreconditionFailed" or status == 412


class S3SegmentUploader:
    """The :class:`~exp.runtime.capture.segments.writer_types.SegmentUploader` for a bucket."""

    def __init__(
        self,
        bucket: str,
        client: BaseClient,
        *,
        encryption: Mapping[str, object] | None = None,
        content_type: str = DEFAULT_SEGMENT_FORMAT.content_type,
    ) -> None:
        """Bind a bucket and a client; ``encryption`` is added to every write."""
        self._bucket = bucket
        self._client = client
        self._encryption = dict(encryption or {})
        self._content_type = content_type

    @classmethod
    def from_settings(
        cls,
        settings: S3SegmentStorageSettings,
        *,
        upload_threads: int = 2,
        content_type: str = DEFAULT_SEGMENT_FORMAT.content_type,
    ) -> S3SegmentUploader:
        """An uploader with a client sized to ``upload_threads``."""
        return cls(
            settings.bucket,
            s3_client(settings, max_pool_connections=upload_threads),
            encryption=sse_arguments(settings.sse, kms_key_id=settings.kms_key_id),
            content_type=content_type,
        )

    def put_segment(self, key: str, file: Path, size: int) -> None:
        """Create ``key`` from ``file``; an existing key (an earlier attempt) is success."""
        try:
            if size <= SINGLE_PUT_MAX_BYTES:
                with file.open("rb") as body:
                    self._client.put_object(
                        Bucket=self._bucket,
                        Key=key,
                        Body=body,
                        ContentLength=size,
                        ContentType=self._content_type,
                        IfNoneMatch="*",
                        **self._encryption,
                    )
            else:
                self._multipart(key, file)
        except ClientError as error:
            if _precondition_failed(error):
                return
            raise

    def _multipart(self, key: str, file: Path) -> None:
        """Upload in 8 MiB parts; abort the upload on any failure (the writer retries)."""
        upload = self._client.create_multipart_upload(
            Bucket=self._bucket, Key=key, ContentType=self._content_type, **self._encryption
        )
        upload_id = upload["UploadId"]
        parts: list[dict[str, object]] = []
        try:
            with file.open("rb") as source:
                number = 1
                while chunk := source.read(PART_BYTES):
                    answer = self._client.upload_part(
                        Bucket=self._bucket,
                        Key=key,
                        UploadId=upload_id,
                        PartNumber=number,
                        Body=chunk,
                    )
                    parts.append({"PartNumber": number, "ETag": answer["ETag"]})
                    number += 1
            self._client.complete_multipart_upload(
                Bucket=self._bucket,
                Key=key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
                IfNoneMatch="*",
            )
        except BaseException:
            # A store's abort-incomplete lifecycle rule removes it eventually otherwise.
            with contextlib.suppress(ClientError):
                self._client.abort_multipart_upload(
                    Bucket=self._bucket, Key=key, UploadId=upload_id
                )
            raise

    def close(self) -> None:
        """Close the client's connection pool."""
        self._client.close()
