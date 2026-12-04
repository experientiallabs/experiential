# Gateway capture segments

The gateway's native collector hands every capture record to a destination. The
segment destination in `exp.runtime.capture.segments` batches those records into
immutable segment files and uploads them to S3-compatible object storage (AWS S3,
MinIO, Cloudflare R2, Ceph). It writes only: reading segments back, loading them into
a database and any user interface belong to the consuming application.

## Format

A segment is one file holding many records:

```
b"XSEG\x01\n"
per record:  b"R" u64 payload_len payload u32 header_len header_json
footer:      b"F" u32 index_len index_json u32 index_len b"XSEGEND\n"
```

Integers are big-endian. The header follows its payload because a capture payload is a
zstd frame whose length and digest are known only once it is written. The footer index
lists every record's offset, so a reader finds each record from the tail. Every record
header carries its own consent facts (erasure generation, retention requirement, upload
deadline, capture time, storage plan), so a sealed segment is self-describing after a
restart. Segment keys are `segments/<source>/<yyyy>/<mm>/<dd>/<hh>/<segment_id>.xseg`.

A capture payload is a raw capture frame (`raw.py`): a zstd frame holding a header line
and the collector's own record bytes. A record too large for memory arrives as a split
record, a small skeleton plus part files, and is framed from disk (`split_records.py`).

The record header schema is a parameter (`SegmentHeaderCodec`); the default header is
`SegmentRecordHeader`. The names a deployment's segments carry (footer `format`, raw
capture `format`, upload `Content-Type`, announcement source) are a `SegmentFormat`, so
a deployment that already stores segments keeps its existing names.

## Writer

`SegmentWriter` appends records to local segment files under a disk budget and returns as
soon as a record is framed on disk, never after the upload.

- A full budget keeps a metadata-only record instead of the content and never refuses
  the request; a budget reserve keeps retention-required traffic from being stored
  metadata-only without being counted, and `accepting_retained()` lets admission refuse it instead.
- A segment whose seal fails is lost: its records are counted lost, its file is removed and
  its lane and budget are released (a file that cannot be removed stays charged and is
  recovered by the next start). A record whose own append triggered that seal is reported
  `METADATA_ONLY`, never `STORED`.
- `close()` waits, within its drain bound, for records still being framed and segments
  still being sealed, so they are sealed and uploaded with the rest. Each record left on
  disk is counted once as a shutdown loss (a lane still busy at the bound is counted when
  it is handed back), and appends after `close()` are refused.
- Sealed segments upload from a bounded retry loop. A record is never uploaded after its
  consent deadline; the segment is rewritten without it. The rewritten copy is reserved in
  the disk budget while it exists beside the original; without room the rewrite waits for
  a later attempt.
- The budget charges every record its frame and its footer index entry, and the record that
  opens a segment the segment's fixed bytes, so sealed footers never exceed it.
- After a restart the writer uploads what an earlier process left and reseals torn files.
  Several live writers may share one directory: each holds a lock on its own owner file and
  names its segments `<segment id>.<owner id>.xseg`, and a start claims (by an atomic
  rename) only the files of a writer whose owner lock is free and that no writer still
  holds open.
- An optional announcer sends an object-created notification for each uploaded segment.
- Loss counters and per-tier drop reports are callbacks (`on_loss`, `on_drops`).

The segment directory must be on a disk local to its host (for example a pod-local or
instance volume): ownership and recovery rely on kernel file locks, which only exclude
processes of one machine. A directory on a known network filesystem (NFS, SMB, CephFS and
similar, read from the Linux mount table) is refused at startup.

## S3-compatible upload

`S3SegmentUploader` puts each segment create-only (`If-None-Match: *`): a retry that finds
the key already written (`412 PreconditionFailed`) is success, while a `409
ConditionalRequestConflict` is a failure the writer retries. Up to 64 MiB is one `PutObject`; larger segments use
a multipart upload of 8 MiB parts. Credentials come from settings or boto3's default
chain. Settings are read from `EXP_CAPTURE_S3_*`:

| Variable | Meaning |
|---|---|
| `EXP_CAPTURE_S3_BUCKET` | Destination bucket (required). |
| `EXP_CAPTURE_S3_REGION` | Region, default `us-east-1`. |
| `EXP_CAPTURE_S3_ENDPOINT_URL` | S3-compatible endpoint; addressed by path when set. |
| `EXP_CAPTURE_S3_ACCESS_KEY_ID`, `EXP_CAPTURE_S3_SECRET_ACCESS_KEY`, `EXP_CAPTURE_S3_SESSION_TOKEN` | Static credentials; both of the pair or neither. |
| `EXP_CAPTURE_S3_SSE` | `aws:kms`, `AES256` or `bucket-default` (send no header). |
| `EXP_CAPTURE_S3_KMS_KEY_ID` | Key for `aws:kms`. |

The destination runs on POSIX hosts and needs the `zstandard` package.
