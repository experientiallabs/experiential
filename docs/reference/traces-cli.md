# `exp traces`: read hosted traces, sessions and requests

`exp traces` lists, opens and searches the traces, sessions and requests your organization sent
through the hosted Experiential gateway. It is a small standalone client of the public
organization API (the Management API's "Sessions and traces" and "Request log" routes) and needs
no setup beyond `exp login`.

## Sign in

`exp traces` reuses the organization key that `exp login` saved in the user-data credential
file. As for every other connection, a non-empty `EXPLABS_API_KEY` wins over the saved login.
The API origin is the hosted gateway origin without `/v1`: `https://api.experientiallabs.ai` by
default, or the origin of `EXP_GATEWAY_URL` when that is set. A login saved for one origin is
never sent to another.

What a key reads follows the Platform: a key created by an organization admin reads the whole
organization; a key created by a member reads only that member's requests. Another member's
trace or session reads as not found.

## Commands

| Command | API route (under `/api/orgs/{org_id}`) | Prints |
|---|---|---|
| `exp traces list` | `GET /traces` | `{"traces": [...], "next_cursor"}` |
| `exp traces get TRACE_ID` | `GET /traces/{trace_id}/tree` | The span tree: `roots`, each with nested `children` |
| `exp traces search TRACE_ID TEXT` | `GET /traces/{trace_id}/search` | `{"hits": [...], "next_cursor"}` |
| `exp traces sessions list` | `GET /sessions` | `{"sessions": [...], "next_cursor", "total"}` |
| `exp traces sessions get SESSION_ID` | `GET /sessions/{id}` and `GET /sessions/{id}/tree` | The span tree plus `session` totals, `prev_session_id`, `next_session_id` |
| `exp traces sessions requests SESSION_ID` | `GET /sessions/{id}/requests` | `{"requests": [...], "next_cursor"}`, in start order |
| `exp traces sessions search SESSION_ID TEXT` | `GET /sessions/{id}/search` | `{"hits": [...], "next_cursor"}` |
| `exp traces requests list` | `GET /usage/requests` | `{"requests": [...], "next_cursor", "total"}` |
| `exp traces requests get REQUEST_ID [--body]` | `GET /usage/requests/{id}` | One flat request; `--body` adds the stored prompt and response |
| `exp traces requests search TEXT` | `GET /requests/search` | `{"hits": [...], "next_cursor"}`; each hit's request names its `trace_id` and `session_id` |

Every command first reads `GET /api/whoami` for the key's organization id.

Search across the whole organization is request-grained: `exp traces requests search` returns
matching requests, and each names the trace and session it belongs to. `exp traces search` and
`exp traces sessions search` look inside one trace or session.

## Output

JSON is the default, for agents and scripts. It is indented on a terminal and compact when piped.
A trace or session prints its span tree nested by parent, exactly as the API returns it: each
node carries `id` (a gateway request's node id is its request id), `kind` (`request`, `llm`,
`tool`, `agent` or `span`), `name`, `status`, timing, tokens, cost and `children`. Lists print
their rows flat. `--format table` prints tables and indented trees for people.

## Filters and paging

List and organization-wide search commands take the API's request filters: `--window`
(`24h`, `7d`, `30d`) or `--start` and `--end` (RFC 3339), `--model`, `--provider`, `--key`,
`--end-user`, `--status`, `--failure-class`, `--session`, `--trace-id`, `--path`, `--lane`,
`--tag key:value`, `--check`, `--check-label`, `--check-score`, `--tool`, `--country`,
`--exclude field:value`, and `--cost-min`/`--cost-max` (nano-USD), `--latency-min`/`--latency-max`,
`--ttft-min`/`--ttft-max` (milliseconds), `--tokens-min`/`--tokens-max`. Multi-value options repeat.
Any other documented parameter goes through `--param NAME=VALUE`, for example the session-total
bounds `--param requests_min=10`.

Every list and search prints `next_cursor`. To read the next page, repeat the same command with
the same filters and add `--cursor NEXT_CURSOR`; a `null` cursor is the last page.

```bash
exp traces list --window 7d --status failed --limit 20
exp traces list --window 7d --status failed --limit 20 --cursor eyJ2IjoxLCJrIjoi...
exp traces get 4bf92f3577b34da6a3ce929d0e0e4736
exp traces sessions get run-42 --format table
exp traces requests search timeout --model gpt-6-luna
exp traces requests get req_01JD8ZK4M2Q7V9X3N5T6B8C0EF --body
```

## Errors, retries and exit status

Errors print the API's sentence and its code to standard error. A rate-limited read (429) is
retried once after its `Retry-After`; a temporarily unavailable read (503) or a connection failure
is retried up to three times with backoff. Exit status:

| Status | Meaning |
|---|---|
| 0 | Success |
| 2 | Bad request or invalid usage (HTTP 400 or 422) |
| 3 | Not found (HTTP 404) |
| 4 | Not signed in, or the key was refused (HTTP 401 or 403); run `exp login` |
| 5 | Still rate limited after the retry (HTTP 429) |
| 1 | Any other failure |
