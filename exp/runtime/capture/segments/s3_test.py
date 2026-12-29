"""The S3-compatible uploader: create-only puts, multipart, encryption and settings."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, cast

import pytest
from botocore.client import BaseClient
from botocore.exceptions import ClientError
from pydantic import ValidationError

from exp.runtime.capture.segments import s3
from exp.runtime.capture.segments.s3 import (
    S3SegmentStorageSettings,
    S3SegmentUploader,
    sse_arguments,
)


class _Client:
    """Records the calls the uploader makes; can answer a create-only conflict or fail."""

    def __init__(self, *, put_error: str | None = None, fail_part: int | None = None) -> None:
        """Configure optional single-part and multipart write failures."""
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.put_error = put_error
        self.fail_part = fail_part
        self.closed = False

    def _error(self, code: str, status: int, operation: str) -> ClientError:
        """Build the SDK error for the simulated storage response."""
        return ClientError(
            {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, operation
        )

    def put_object(self, **arguments: object) -> dict[str, object]:
        """Record a single-object write and apply the configured failure."""
        body = cast(BinaryIO, arguments["Body"])
        self.calls.append(("put_object", {**arguments, "Body": body.read()}))
        if self.put_error is not None:
            status = {"PreconditionFailed": 412, "ConditionalRequestConflict": 409}
            raise self._error(self.put_error, status.get(self.put_error, 500), "PutObject")
        return {}

    def create_multipart_upload(self, **arguments: object) -> dict[str, object]:
        """Record the start of an upload and assign its fixture ID."""
        self.calls.append(("create_multipart_upload", arguments))
        return {"UploadId": "upload-1"}

    def upload_part(self, **arguments: object) -> dict[str, object]:
        """Record a numbered part and fail the selected part when requested."""
        number = arguments["PartNumber"]
        self.calls.append(("upload_part", {k: v for k, v in arguments.items() if k != "Body"}))
        if number == self.fail_part:
            raise self._error("InternalError", 500, "UploadPart")
        return {"ETag": f"etag-{number}"}

    def complete_multipart_upload(self, **arguments: object) -> dict[str, object]:
        """Capture the final list of uploaded parts."""
        self.calls.append(("complete_multipart_upload", arguments))
        return {}

    def abort_multipart_upload(self, **arguments: object) -> dict[str, object]:
        """Record cancellation of an incomplete upload."""
        self.calls.append(("abort_multipart_upload", arguments))
        return {}

    def close(self) -> None:
        """Mark the storage client closed."""
        self.closed = True


def _uploader(client: _Client, **options: object) -> S3SegmentUploader:
    """Create an uploader backed by the recording client."""
    return S3SegmentUploader("segments-bucket", cast(BaseClient, client), **options)  # ty: ignore[invalid-argument-type]


def test_a_small_segment_is_one_create_only_put(tmp_path: Path) -> None:
    """The file's bytes go up with its length, content type and the configured encryption."""
    file = tmp_path / "a.xseg"
    file.write_bytes(b"segment bytes")
    client = _Client()
    uploader = _uploader(
        client, encryption=sse_arguments("aws:kms", kms_key_id="key-1"), content_type="x/y"
    )
    uploader.put_segment("segments/gateway/a.xseg", file, file.stat().st_size)
    [(name, arguments)] = client.calls
    assert name == "put_object"
    assert arguments == {
        "Bucket": "segments-bucket",
        "Key": "segments/gateway/a.xseg",
        "Body": b"segment bytes",
        "ContentLength": 13,
        "ContentType": "x/y",
        "IfNoneMatch": "*",
        "ServerSideEncryption": "aws:kms",
        "SSEKMSKeyId": "key-1",
        "BucketKeyEnabled": True,
    }
    uploader.close()
    assert client.closed


def test_an_existing_key_is_success_and_other_errors_raise(tmp_path: Path) -> None:
    """A 412 means an earlier attempt landed; any other failure is the writer's to retry."""
    file = tmp_path / "a.xseg"
    file.write_bytes(b"x")
    _uploader(_Client(put_error="PreconditionFailed")).put_segment("k", file, 1)
    with pytest.raises(ClientError):
        _uploader(_Client(put_error="InternalError")).put_segment("k", file, 1)


def test_a_conditional_conflict_is_retried_not_taken_for_an_existing_object(
    tmp_path: Path,
) -> None:
    """A 409 is a conflicting concurrent write that may have left no object: retry it."""
    file = tmp_path / "a.xseg"
    file.write_bytes(b"x")
    with pytest.raises(ClientError):
        _uploader(_Client(put_error="ConditionalRequestConflict")).put_segment("k", file, 1)


def test_a_large_segment_uploads_in_parts_and_aborts_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parts are read one at a time; a failed part aborts the multipart upload."""
    monkeypatch.setattr(s3, "SINGLE_PUT_MAX_BYTES", 10)
    monkeypatch.setattr(s3, "PART_BYTES", 8)
    file = tmp_path / "big.xseg"
    file.write_bytes(bytes(range(20)))
    client = _Client()
    _uploader(client).put_segment("big", file, 20)
    assert [name for name, _ in client.calls] == [
        "create_multipart_upload",
        "upload_part",
        "upload_part",
        "upload_part",
        "complete_multipart_upload",
    ]
    complete = client.calls[-1][1]
    assert complete["MultipartUpload"] == {
        "Parts": [{"PartNumber": n, "ETag": f"etag-{n}"} for n in (1, 2, 3)]
    }
    assert complete["IfNoneMatch"] == "*"
    failing = _Client(fail_part=2)
    with pytest.raises(ClientError):
        _uploader(failing).put_segment("big", file, 20)
    assert failing.calls[-1][0] == "abort_multipart_upload"


def test_settings_read_the_neutral_environment() -> None:
    """Endpoint, region, credentials and encryption come from EXP_CAPTURE_S3_* variables."""
    settings = S3SegmentStorageSettings.from_env(
        {
            "EXP_CAPTURE_S3_BUCKET": "segments-bucket",
            "EXP_CAPTURE_S3_ENDPOINT_URL": "http://minio:9000",
            "EXP_CAPTURE_S3_ACCESS_KEY_ID": "id",
            "EXP_CAPTURE_S3_SECRET_ACCESS_KEY": "hunter2-value",
            "EXP_CAPTURE_S3_SSE": "AES256",
        }
    )
    assert settings.endpoint_url == "http://minio:9000"
    assert settings.region == "us-east-1"
    assert settings.sse == "AES256"
    assert "hunter2-value" not in repr(settings)
    client = s3.s3_client(settings, max_pool_connections=2)
    assert client.meta.endpoint_url == "http://minio:9000"
    client.close()


@pytest.mark.parametrize(
    ("environ", "message"),
    [
        ({}, "EXP_CAPTURE_S3_BUCKET"),
        ({"EXP_CAPTURE_S3_BUCKET": "bucket", "EXP_CAPTURE_S3_SSE": "rot13"}, "EXP_CAPTURE_S3_SSE"),
        ({"EXP_CAPTURE_S3_BUCKET": "bucket", "EXP_CAPTURE_S3_SSE": "aws:kms"}, "kms_key_id"),
        (
            {"EXP_CAPTURE_S3_BUCKET": "bucket", "EXP_CAPTURE_S3_ACCESS_KEY_ID": "id"},
            "set together",
        ),
    ],
)
def test_settings_refuse_incomplete_configuration(environ: dict[str, str], message: str) -> None:
    """A missing bucket, an unknown mode, a keyless KMS mode and half a credential are refused."""
    with pytest.raises((ValueError, ValidationError), match=message):
        S3SegmentStorageSettings.from_env(environ)


def test_encryption_arguments_by_mode() -> None:
    """KMS names its key, AES256 uses the store's key, bucket-default sends nothing."""
    assert sse_arguments("bucket-default", kms_key_id=None) == {}
    assert sse_arguments("AES256", kms_key_id=None) == {"ServerSideEncryption": "AES256"}
    assert sse_arguments("aws:kms", kms_key_id="k")["SSEKMSKeyId"] == "k"
