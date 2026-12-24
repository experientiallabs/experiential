# Cloud agent run event streams (SSE)

What `GET /api/cloud-agents/{agentId}/runs/{runId}/events` sends, one file per
event kind (docs/cloud-agents-api.md "Run events"). Each file is a complete
turn so the kind is seen in context: a `retry:` line, then one `id: <seq>` +
`data: <RunEvent JSON>` frame per event, ending on `run_end`. The first line
(an SSE comment) says where the turn came from.

They are derived from the cloud agent host's golden outputs
(`packages/cloud-agent-host/test/fixtures/*.events.json`: real Claude Code runs
mapped to RunEvents), with the run id set to a fixed uuid. `thinking`,
`question` and `files` are SYNTHETIC: one hand-written event inserted into the
`bash-partials` turn. Cloud agents emit `thinking`; they do not emit `question`
or `files` today, but both are part of the shared vocabulary and a client must
tolerate them. Live streams also carry `: ping` heartbeat comments, not shown.

`full-turn.events.json` is the same turn as `full-turn.sse` as a JSON array;
`explabs/api/routes/cloud_agents_v1_test.py` streams it through the route.
