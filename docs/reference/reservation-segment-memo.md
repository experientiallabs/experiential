# Reservation segment memo

The input reservation counts prompt text with the o200k BPE (see
[gateway-architecture.md](gateway-architecture.md)). With `EXP_GATEWAY_RESERVATION_SEGMENT_MEMO=1` (off by default) a prompt longer than two 64 KiB segments is counted segment by segment, cut where no o200k pre-token can span the boundary, and each segment's count is remembered per process under its SHA-256 (digests and integers only, at most 32,768 entries for ten minutes). A coding-agent session's unchanged prefix is then a hash lookup on its next turn instead of a re-encode; the count is identical either way. The worker's `/metrics` exports `exp_gateway_reservation_segment_memo_hits_total` and `_misses_total`.

## Why the count is exact

Segments are cut only at a pre-tokenization reset: a newline directly followed by a letter. No o200k
pattern alternative matches across it and the pattern has no look-behind, so BPE merges never cross
a cut and the count of the whole is exactly the sum of the segment counts (the same property
`reservation_token_bound` uses for its window split). A boundary depends only on the text before it,
so a shared prefix yields the same leading segments. `reservation_segment_memo_test.py` checks the
sum against one full encode over adversarial and real text.
