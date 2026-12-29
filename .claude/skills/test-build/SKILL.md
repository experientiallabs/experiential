---
name: test-build
description: Verify trace preparation, reuse and build preflight against a local export.
---

# Test trace preparation

Use a fresh temporary directory as ROOT and a local JSON or JSONL export as FILE.
Choose the matching FORMAT from the source table in [ingest.md](../../../docs/reference/ingest.md).
Do not commit the export or generated evidence.

1. Run `exp build prepare demo --root ROOT --traces FILE --source FORMAT --dry-run`.
   Check the accepted traces, exclusions, redactions and $0 estimate. ROOT must remain absent.
2. Repeat without `--dry-run`. Inspect the saved report and record the checkpoint and digest.
3. Repeat the command with identical source bytes. Check that it reuses the checkpoint.
4. On another absent root, run `exp build run demo --root ROOT --traces FILE --source FORMAT`.
   Check that all unavailable stages are reported before any output is written.
