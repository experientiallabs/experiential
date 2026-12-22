# exp-code

exp-code is Experiential's open-source coding and cowork agent. Run it in any folder and it
reads your files, writes and runs code, searches the web, and hands back finished work: code,
reports, spreadsheets, decks and PDFs. It is the same agent that powers Chat on the
Experiential platform.

- **Every model on the Experiential gateway.** Models come from the gateway's
  `GET /v1/models`; every call goes through your local `exp` gateway or the hosted one, with
  its cost reported per turn.
- **Cowork tools.** A visible task list (`todo_write`), clarifying questions (`ask_user`), web
  search and page reading (`web_search`, `web_fetch`), and document skills for Word, Excel,
  PowerPoint, PDF, charts, and data analysis.
- **Media tools.** On the hosted gateway the agent calls the platform's other models: it draws
  and edits pictures (`generate_image`, `edit_image`), reads text aloud (`speak`), transcribes
  recordings (`transcribe`) and makes short video clips (`generate_video`), saving each result
  under `generated/`.
- **A full terminal agent.** An interactive terminal UI, sessions you can continue, automatic
  context compaction, `/model` to switch models, `/usage` for the session's tokens and cost,
  your own extensions, skills and MCP servers, and print, JSON and RPC modes for scripts.
- **A headless runner.** A file-protocol runner that executes one agent run inside a sandbox,
  for products that host agent sessions.

We recommend the CLI for everyday use. The [Exp Desktop app](../docs/reference/exp-code-desktop.md#download-and-install)
is **in beta** for Apple Silicon Macs and x64 Linux.

## Log in

```bash
exp-code login        # opens your browser: sign in, pick an organization, approve
exp-code              # start working in the current folder
```

`exp-code login` starts a one-time listener on `127.0.0.1`, opens the Experiential platform's
approval page, and receives an organization API key named `exp-code (<hostname>)` once you
approve. The key is checked against the gateway (`GET /v1/models`) and saved in
`~/.exp-code/agent/credentials.json`, readable only by you.

| Command | What it does |
|---|---|
| `exp-code login --no-browser` | Prints the approval URL to open on another device and reads the key it shows as a hidden paste (needs an interactive terminal). |
| `exp-code login --status` (or `exp-code whoami`) | Shows which key is in use and where it comes from, masked. |
| `exp-code logout` | Removes the saved key from this computer. The key stays valid until you revoke it on your organization's API keys page. |

Prefer an environment variable? Set `EXP_API_KEY=xpl_...` instead; `EXP_API_KEY` and
`EXP_GATEWAY_KEY` always take precedence over the saved login. Starting the interactive UI with
no key anywhere offers to log in first. `EXP_PLATFORM_URL` points login at another platform origin.
There are no provider credentials to manage, so `exp-code auth` (the vendor-provider command of the
agent exp-code is built on) only points at these commands.

## Install

exp-code needs Node.js 22.19 or newer.

```bash
exp code                       # through the Experiential CLI (recommended)
npx exp-code                   # or directly
npm install -g exp-code        # or installed globally
```

`exp-code` on npm is the short name for `@experiential-labs/exp-code` (its source is in
[`alias/`](alias)): it depends on the scoped package and starts its binary, so both names run the
same program.

`exp code` runs the exp-code release pinned by your installed `experiential` package (through
`npx --yes @experiential-labs/exp-code@<version>`), points it at the right gateway, and passes every argument on.
For development, `EXP_CODE_DIR=/path/to/agent exp code` runs a built checkout instead.

### Updates

Once a day, the interactive terminal UI asks the npm registry for the latest release (the
`latest` version of `@experiential-labs/exp-code`, whichever name you installed) in the
background (a 3 second limit, silent on any failure) and, when it is newer than yours, shows one
line such as:

```
exp-code 0.1.10 is available (you have 0.1.9). Update: npm install -g exp-code@latest
```

The answer is cached in `~/.exp-code/cache/update-check.json`. There is no check in print, JSON
or RPC mode, in the headless runner, without a terminal, in CI (`CI` set), offline, or with
`EXP_CODE_NO_UPDATE_CHECK=1`. `exp-code update` updates exp-code the way it was installed:

| Installed with | `exp-code update` |
|---|---|
| `npm install -g exp-code` (or pnpm, bun) | Runs `npm install -g exp-code@latest` (or `pnpm add -g`, `bun add -g`). |
| `npm install -g @experiential-labs/exp-code` (or pnpm, bun) | Runs `npm install -g @experiential-labs/exp-code@latest`: installing `exp-code` beside it would collide on the `exp-code` binary. |
| `exp code` | Runs `uv tool upgrade experiential` or `pipx upgrade experiential`, or prints `pip install -U experiential`: the `experiential` package pins the exp-code release `exp code` runs. |
| `npx` | Prints `npx exp-code@latest`. |
| A source checkout | Prints `git pull && npm ci && npm run build`. |

`exp-code update --extensions`, `--models`, `--extension <source>` and `<source>` update installed
extensions and model catalogs; `--all` updates exp-code and then the extensions.

## Gateway setup

| Gateway | How exp-code finds it |
|---|---|
| Hosted (`https://api.experientiallabs.ai/v1`) | `exp-code login` once, or `EXP_API_KEY=xpl_...`, or `exp login` once and launch with `exp code` |
| Local `exp` gateway (`http://127.0.0.1:8000/v1`) | `EXP_GATEWAY_KEY` set to the virtual key the gateway issued |

`exp code` prefers a local gateway that is running and accepts `EXP_GATEWAY_KEY`, and otherwise
uses the hosted gateway with `EXP_API_KEY`, `EXPLABS_API_KEY`, or your `exp login` credential.
It never starts a gateway: start one with `exp` in another terminal (its first run prints the
key). Run directly, exp-code reads these variables, and falls back to the key `exp-code login`
saved when neither key variable is set:

| Variable | Meaning |
|---|---|
| `EXP_API_KEY` | Hosted gateway key. Selects the hosted gateway. |
| `EXP_GATEWAY_KEY` | Local gateway key. Selects the local gateway when no hosted key is set. |
| `EXP_CODE_GATEWAY` | `hosted` or `local`, to choose explicitly. |
| `EXP_CODE_BASE_URL` | Another base URL for the chosen gateway. |
| `EXP_CODE_MODEL` | Default model alias (otherwise `experiential-large` when listed, else the first alias the gateway lists). An alias the gateway does not list is passed over with a one-line note, for your saved model or the default, as `--model` refuses it; when the listing cannot be read it is used as set. |
| `EXP_CODE_WIRE` | Force one wire API: `completions`, `responses`, or `messages`. |
| `EXP_CODE_HOME` | Configuration directory (default `~/.exp-code`). |
| `EXP_CODE_PLATFORM_TOOLS` | `0` (or `false`, `off`, `no`) turns off the tools that read your organization's Experiential data. See [Working with your Experiential data](#working-with-your-experiential-data). |
| `EXP_PLATFORM_URL` | Platform origin `exp-code login` opens (default `https://platform.experientiallabs.ai`). |
| `EXP_CODE_NO_UPDATE_CHECK` | `1` turns off the daily check for a newer release. |
| `EXP_CODE_RESUME_TABS` | `0` starts the terminal UI with one new tab instead of reopening the folder's tabs (see [Tabs](#tabs)). |
| `EXP_CODE_NPM_REGISTRY` | Registry the update check reads (default `https://registry.npmjs.org`). |

Every model runs through the gateway, which does the routing and fallback. exp-code does not
load direct vendor providers, so vendor keys in your environment (`GEMINI_API_KEY`,
`OPENAI_API_KEY`, ...) add no models, and `/model`, `--model` and `--list-models` show only the
gateway's aliases. A model saved as a direct provider's (such as `google/gemini-4-neon`) or named
that way with `--model` moves to the gateway alias of the same id, or to the default model when the
gateway does not list it.

The model listing is cached for five minutes in `~/.exp-code/cache/` (keyed by a digest of the
endpoint and key; the key is never written). When the gateway cannot answer the listing (it is
unreachable, times out, or answers 408, 429 or 5xx) and an older listing is cached, exp-code starts
on the older listing and says so; a refused key (401 or 403) never falls back. Keys go only in
`EXP_API_KEY`, `EXP_GATEWAY_KEY` or the saved login: `--api-key` is refused, because a key on the
command line is visible to other local users. Each alias uses Chat Completions by default; OpenAI
reasoning families (`gpt-5*`, `gpt-6*`, `o*`, `codex*`) use the Responses API, and `claude*`
aliases on the hosted gateway use the Anthropic Messages API. The gateway reports each call's
settled cost, which exp-code shows as the cost of the turn.

## Configuration directory

exp-code keeps its own configuration in `~/.exp-code/agent` (settings, saved credentials,
sessions, extensions, skills). In a project it reads `AGENTS.md` for instructions and `.exp-code/`
for project settings and resources (`.exp-code/settings.json`, `.exp-code/extensions/`,
`.exp-code/skills/`, `.exp-code/prompts/`). Install telemetry is off, so `/settings` does not offer it.

These variables tune the terminal agent:

| Variable | Meaning |
|---|---|
| `EXP_CODE_SESSION_DIR` | Session storage directory (overridden by `--session-dir`). |
| `EXP_CODE_OFFLINE` | `1` disables startup network operations, as `--offline` does. |
| `EXP_CODE_CACHE_RETENTION` | `long` asks for long prompt-cache retention where the model supports it. |
| `EXP_CODE_EXPERIMENTAL` | `1` turns on experimental features. |
| `EXP_CODE_CODEMODE_MAX_WORKERS` | Maximum parallel codemode script workers. |
| `EXP_CODE_CLIPBOARD_OSC52` | `1` also copies through the terminal (OSC 52), as over SSH. |
| `EXP_CODE_HARDWARE_CURSOR` | `1` uses the terminal cursor instead of the drawn one. |
| `EXP_CODE_CLEAR_ON_SHRINK` | `1` clears the screen when the UI shrinks. |
| `EXP_CODE_TRUE_COLOR` | `1` or `0` overrides true-color detection. |
| `EXP_CODE_HYPERLINKS` | `1` or `0` overrides terminal hyperlink detection. |
| `EXP_CODE_IMAGE_PROTOCOL` | Inline image protocol (`kitty`, `iterm2`, or `none`). |
| `EXP_CODE_PROGRAM_STATUS` | `1` or `0` states whether the terminal supports program status (OSC 7501) instead of asking it. |
| `EXP_CODE_TUI_ESC_TIMEOUT` | Milliseconds to wait after Esc for an escape sequence. |
| `EXP_CODE_TIMING` | `1` prints startup timings (debugging). |
| `EXP_CODE_STARTUP_BENCHMARK` | `1` measures interactive startup and exits (debugging). |
| `EXP_CODE_TUI_DEBUG` | `1` writes terminal UI debug logs. |
| `EXP_CODE_TUI_DEBUG_REDRAW` | `1` logs full redraws (debugging). |
| `EXP_CODE_TUI_WRITE_LOG` | File that receives every terminal write (debugging). |

Shell commands the agent runs see `EXP_CODE_AGENT=true`, `EXP_CODE_SESSION_ID`,
`EXP_CODE_SESSION_FILE`, `EXP_CODE_SESSION_PROVIDER`, `EXP_CODE_SESSION_MODEL` and
`EXP_CODE_SESSION_REASONING_LEVEL`. They never see the gateway key exp-code runs on
(`EXP_API_KEY`, `EXP_GATEWAY_KEY` and `EXPLABS_API_KEY` are removed), so a test script, build
step or injected instruction the agent runs cannot read it. Commands you run yourself with `!`
keep your whole environment.

## Modes

```bash
exp-code                                  # interactive terminal UI
exp-code -p "Fix the failing test"        # print the answer and exit
exp-code --mode json "List the TODOs"     # one JSON event per line
exp-code --mode rpc                       # JSON-RPC over stdin/stdout
exp-code --model experiential/<alias>     # pick a model
exp-code -c                               # continue the last session
```

Text piped into exp-code (`git diff | exp-code -p "Review this"`) is added before the prompt.
When the prompt is on the command line and nothing arrives on a piped stdin within 5 seconds,
exp-code warns on stderr and runs the prompt alone, so a script or CI step that leaves stdin open
never hangs. Redirect stdin from `/dev/null` when there is nothing to pipe.

exp-code refuses, before any call, what can only fail or be billed for nothing: a print or JSON
run with no prompt, an empty one or one of only whitespace (exit code 2, with the usage), stdin
that is not text (a NUL byte or bytes that are not UTF-8, such as an image or an archive; exit
code 2: name the file in the prompt for the agent to read instead), and in every mode a prompt
larger than the model's input budget (its window less the output it reserves, estimated at four
characters a token), with the model's limits and what to do instead.

`exp-code --help` lists every flag. The JSON and RPC formats are described in the reference
docs linked under [Acknowledgements](#acknowledgements). `-p` and `--mode json` exit 1 when the
turn fails (a refused or failed gateway call, or an abort) and 0 when it answers; a gateway
refusal reads `Gateway error <status> (<type>, <code>): <message>`.

In RPC mode, closing stdin ends the process once the running turn and every command still being
handled have finished, so `echo '{"type":"prompt","message":"..."}' | exp-code --mode rpc` writes
the whole turn. A dialog an extension opens after stdin has closed is answered as cancelled.

A session is open in one exp-code at a time. Each process claims the session file it opens
(`~/.exp-code/agent/session-locks/`, with its pid and start time) and releases it when it moves to
another session or exits. Opening a session that another exp-code has open (`-c` in a second
terminal, `--session`, `/resume`) is refused in print, JSON and RPC modes (exit code 1) and inside
the terminal UI; starting the terminal UI on one asks whether to continue in a copy of it (a fork
with its history), start a new session, or quit. `exp-code --fork <session id>` copies a session
that is open elsewhere. The lock of a process that crashed (its pid is gone, or now belongs to a
process started at another time) is cleared on the next start.

The terminal UI restores the terminal on SIGINT, SIGTERM and SIGHUP from another process
(`kill -INT <pid>` exits with code 130); Ctrl+C inside it stays a key (clear, then quit), and
Ctrl+Z still suspends.

exp-code remembers your choices. A model you pick (with `/model`, `/model <name>` or Ctrl+P) is
the one the next session starts on, and a thinking level you pick (Shift+Tab or `/thinking`) is
kept for that model and used again whenever you select it. Settings changed in `/settings` are
saved as you change them. `--model` and `EXP_CODE_MODEL` choose the model for one run and are
never saved. With no saved choice, new sessions start on `experiential-large` when the
gateway lists it (otherwise the first alias it lists). When the gateway no longer lists your saved
model, the session starts on that default with a one-line note, and your choice is used again once
the model is listed.

Ctrl+P (Shift+Ctrl+P backwards) cycles through `experiential-small`,
`experiential-medium` and `experiential-large` when the gateway lists them, then any
models you scoped with `/scoped-models`; with none of those it cycles through every listed model.
Every model is shown and billed under the name you chose: the gateway's routing to the model that
served a call (`experiential-small` answered by `experiential/gpt-6-luna`) appears nowhere,
`/session` included.

Each model's context window and output limit come from the gateway listing
(`context_window_tokens`, `maximum_output_tokens`), and `/thinking` and Shift+Tab offer only the
reasoning levels the model accepts (`supported_reasoning_efforts`). The footer shows the whole
window (for example `1.05M`). That window includes the model's maximum output, which the provider
reserves on every request, so automatic compaction runs before the prompt reaches the window less
that output (about 906K tokens of prompt on a 1.05M window with 128K output). After a compaction
the footer shows an estimate of the compacted context until the next reply reports it. Models
whose window is under 16K tokens are not offered: exp-code's own prompt and tools would leave them
no room to answer. When a session's model is not a gateway model, `web_search` runs on
`experiential-small` if the gateway lists it.

Every model that reasons starts at `medium` thinking, or at the closest level its route accepts
(the next one up, else the next one down: a route offering `none`, `low` and `high` starts at
`high`), unless you chose a level for that model or saved a default level. The level is sent with
every request (`reasoning_effort` on Chat Completions, `reasoning.effort` on Responses), so the
footer always names what the model was asked for. `thinking off` exists only on a route that
accepts the `none` effort; a model that always reasons offers its lowest level instead. A model
without reasoning shows no level.

Compaction asks the model for a summary of the conversation and replaces the older part of the
conversation with it, so exp-code checks the summary first. The request asks for at most 32K
tokens of output (or the model's maximum, when smaller) at no more than `low` reasoning. A summary
cut off at the output limit, empty, or implausibly short for the conversation is asked for once
more, with the model's whole output limit and its lowest reasoning level. When that also fails,
the conversation is kept as it was and exp-code says why; automatic compaction then pauses for that
model in that session, so it is not retried before every call. Run `/compact` to try again, `/model`
to switch to another model, or `/new` to start a fresh session. The same check guards a split
turn's summary and the branch summaries `/tree` writes. When the cut falls inside a turn, the rest of
that turn is kept as it was, so the summary of its beginning describes only what that part shows
and never claims the work is unfinished. The summarizer reads each tool output shortened to its
first 2,000 characters, and is told the assistant saw the whole output, so a summary does not
report a full read as truncated.

A failed model call is retried automatically only when that cannot cost twice for nothing. A
reply that fails after it started streaming (text, reasoning or a tool call) is never sent again,
since a retry re-sends and re-bills the whole prompt and discards what arrived: what arrived is
kept and shown (in print mode, printed before the error, with exit code 1), the error says the
reply was interrupted, and its text goes with your next message, so `continue` picks up where it
stopped. Its tool calls never ran. A failure before any content (an overloaded or rate-limited
gateway, a dropped connection) is retried up to 3 times, after the wait the gateway asked for
(`Retry-After`, or the reset time of an exhausted `x-ratelimit-*` window) and otherwise after 2, 4
and 8 seconds; Esc cancels the wait. A wait longer than 60 seconds (`retry.maxAgentDelayMs` in
settings) is not waited out: the error says how long and until when, and you send the message
again then. Compaction and branch summaries follow the same waits. Every attempt is saved in the
session, so `/usage` and the footer count it.

In the terminal UI, `/bug` opens a new GitHub issue for exp-code prefilled with your exp-code
version, operating system, Node.js version and model (nothing is sent until you submit it), and
`/changelog` links exp-code's release notes. There is no `/share`: it uploaded sessions to a
service outside Experiential; `/export` saves a session as HTML or JSONL (`/export notes.html`,
`/export notes.jsonl`; any other file name is refused, and no name writes HTML to the session
folder). `/hotkeys` lists every key, exp-code's Ctrl+S included. `/help` lists the main
commands and keys, and `/exit` quits like `/quit`. A line whose first word is an unknown command
(`/foo`, or a typo such as `/modle`) is not sent to the model: exp-code says so, suggests the
command it may have meant, and leaves the line in the editor. A line starting with a path
(`/src/app.ts fails`) is sent as written.

Enter on a line with a typed argument runs it as typed: a suggestion completes the line only when
it was shown for the word you are typing (Tab, or Enter on the highlighted one), and an argument
typed exactly (`/model experiential-small`) runs on the first Enter. Keys typed while
exp-code starts are kept and run once the prompt is ready, so a command typed early is a command,
not part of a message. On the command line, a first word that is not a command
(`exp-code frobnicate`) is refused with the list of commands, so it never reaches the model as a
paid prompt: quote a prompt (`exp-code "fix the parser"`), or put `--` before a one-word one
(`exp-code -- refactor`). `exp-code help` is `exp-code --help`.

The first interactive start installs the two file-search helpers (`fd` and `rg`) into
`~/.exp-code/agent/bin` when they are not on your `PATH`, with one line of progress.

## Session usage

`/usage` (or `/cost`) shows what the current session has used so far, in one block:

```text
Usage · session 01a21fa5, started 2026-11-28 00:54Z
  Time          24.5s since start · model 814ms
  Activity      2 prompts · 2 model calls
  Tokens        7,300 input (3,800 cached) · 420 output (180 reasoning) · 7,720 total
  Cost          $0.0533 charged · $0.000912 free (list value, not charged)
  Context       4,380 / 128,000 tokens (3%) on fast-model

  Model                     Calls  Input  Cached  Output     Cost  Out tok/s
  experiential-large      1  3,100       0     240  $0.0533      586.8
  fast-model                    1  4,200   3,800     180     free      444.4

  Organization  Acme Labs · 1,734.57 credits left ($17.35) · today (UTC) $1.235 charged over 42 requests
  History and per-request detail: https://platform.experientiallabs.ai/spend
```

| Line | Where it comes from |
|---|---|
| Time | Wall time since the session was created, plus the summed response time of every model call (`model`) and tool run (`tools`). A resumed session also says how long ago it was opened here and how many of its calls came before. |
| Activity | Your prompts, and every model call the session file records on any branch, including failed calls, compaction summaries and cache warming. |
| Tokens | Each call's reported usage: input is the whole prompt, with the cached part and any cache writes; output includes reasoning tokens when the model reports them. |
| Cost | The settled cost the gateway reported on each call (`usage.cost`), compaction and branch summaries included, summed exactly in nano-dollars. Calls on your own provider key and free or discounted calls show their list value separately; neither is charged. A call with no reported price is counted as unpriced, never estimated. |
| Context | The same figure as the footer: tokens in the current context over the model's window. |
| Model table | One row per model used (switch with `/model`); `Out tok/s` is output tokens over response time. |
| Organization | With a hosted key: the credit balance (`GET /api/v1/credits`) and today's UTC spend (`GET /api/gateway/usage/daily`), read with the same key. It waits at most 3 seconds and turns into a one-line note when the read fails or the gateway is a local `exp` gateway. |

A response still streaming is added when it finishes. A `web_search` makes its own gateway call,
which the dashboard shows but `/usage` does not yet count. In the terminal UI the block is not sent
to the model; in RPC mode it arrives as a notice. `/session` still shows the session file and
message counts.

## Stash a prompt (Ctrl+S)

Halfway through writing a prompt and need to ask something else first? Press **Ctrl+S**: the
prompt is set aside and the input is cleared. Send your other message, and the stashed prompt comes
back into the input by itself. It works the same as Claude Code's Ctrl+S.

| You do | What happens |
|---|---|
| Ctrl+S with text in the input | The text is stashed exactly (new lines, spaces, emoji, large pastes, image and file paths, the cursor position) and the input is cleared. A line below the input shows what is stashed. |
| Ctrl+S again with more text | It is stashed too. Stashed prompts stack, newest on top; nothing is replaced. |
| Ctrl+S on an empty input | The newest stashed prompt comes back. Two quick presses put the text back where it was. |
| Send a message (also a steer while the agent works, a follow-up, or a `!` command) | The newest stashed prompt comes back, but only into an empty input: if you have started typing again, it stays stashed and a hint says so. |
| Built-in commands such as `/model` or `/settings` | Not a send: the stash stays. |
| Ctrl+C, Escape, Up and Down | The stash stays. Stashing a message you recalled with Up brings back the draft it was hiding. |
| `/new`, `/resume`, `/fork` | The stash belongs to the folder, not the session, so it stays. |
| Exit (Ctrl+D, `/quit`) or a crash | The stash is already on disk (`~/.exp-code/agent/prompt-stash/`, readable only by you). The next exp-code started in that folder puts it back in the input and removes the file. |

Input that is only spaces counts as empty. Undo after a stash cannot bring the text back a second
time, and undo after a restore continues the prompt's own edits. Two exp-code windows in the same
folder each keep their own stash (one file per running exp-code, written atomically); a stash is
picked up by a new start only once the exp-code that made it has exited. A stash file that cannot
be read is set aside (renamed `.corrupt`) and ignored.

Ctrl+S reaches exp-code even in terminals that use it to pause output (XON/XOFF flow control):
exp-code puts the terminal in raw mode, which turns that off while it runs and restores it on exit.
To use another key, or none, set `exp-code.prompt.stash` in `~/.exp-code/agent/keybindings.json`,
for example `{ "exp-code.prompt.stash": "alt+s" }` (a list binds several keys; `[]` binds none).
Without a key, `/stash` does the same:

| Command | What it does |
|---|---|
| `/stash <text>` | Stashes the text. |
| `/stash` or `/stash pop` | Brings the newest stashed prompt back into the empty input. |
| `/stash list` | Shows what is stashed, newest first. |
| `/stash drop` | Discards the newest stashed prompt. |
| `/stash help` | Explains the above. |

## Tabs

The terminal UI holds several sessions at once, as tabs: each its own conversation, folder and
model. A tab you switch away from keeps running (its model calls and tools go on); it just does not
draw. With two or more tabs open, a tab bar above the input shows them all:

```
[ 1 fix the tests ]  2 *refactor   3 ?deploy notes   4 +release   Alt+T new · Alt+./, switch
```

`*` working, `?` waiting for your answer, `+` new output since you last looked, `!` its last run
was interrupted. The tab in front is highlighted.

| Key | Command | What it does |
|---|---|---|
| Alt+T | `/tabs new [folder]` | Opens a new tab with a new session, in the front tab's folder or another one. |
| Alt+W | `/tabs close [n]` | Closes the tab (asks first when it is still working; closing stops its run). |
| Alt+. / Alt+, | `/tabs next`, `/tabs prev` | The next / previous tab. |
| Alt+1 .. Alt+9 | `/tabs <n>` | Goes to tab n. |
|  | `/tabs` | Lists the tabs with their folder, model and state. |
|  | `/tabs restore on\|off` | Whether the next start here reopens the tabs (default on). |

The keys work while the input has focus (a dialog or picker keeps its own keys); `/hotkeys` and
`/help` list them. At most 9 tabs are open at once.

- **Questions from a background tab wait for you.** When a tab in the background asks something
  (`ask_user`, or an extension's approval prompt), its tab is marked `?` and a line in the tab in
  front says which tab is waiting; the question opens when you switch to that tab. Nothing takes
  the screen from the tab you are in. Notifications from a background tab are shown when you
  switch to it.
- **Tabs come back.** Quit exp-code and start it again in the same folder: the same tabs reopen
  with their transcripts, the one that was in front first (the others load when you first switch
  to them). A tab whose run was going when exp-code quit, crashed or its terminal closed comes back
  marked interrupted, with a note; it is never run again on its own: send a message to continue.
  `--no-resume-tabs` (or `EXP_CODE_RESUME_TABS=0`, or `/tabs restore off`) starts with one new tab
  instead, `--resume-tabs` reopens them for this start. `-c`, `-r`, `--session` and a prompt on the
  command line open that session in front, with the saved tabs beside it.
- **Where they are saved.** `~/.exp-code/tabs/<digest of the folder>.json` (under `EXP_CODE_HOME`),
  one file per folder you started exp-code in, listing each tab's session file, folder and title.
  The transcripts are the normal session files. Tabs whose session file is gone are dropped, and tab
  files untouched for 30 days (or beyond the newest 200) are removed. One exp-code owns a folder's
  tabs at a time: a second exp-code started in the same folder while the first is open says so and
  does not reopen or save them. `--no-session` saves no tabs.
- `/resume` of a session another tab has open switches to that tab. Each session is open in at most
  one tab and one exp-code process.

## Crons: scheduled prompts

A cron sends a prompt on a schedule, unattended: "every weekday at 9, summarize yesterday's
commits". Manage crons from the shell or from the terminal UI (`/cron` takes the same commands):

```bash
exp-code cron add "every weekday at 9" "Summarize yesterday's commits" --model experiential-small
exp-code cron add "0 */6 * * *" "Check the CI status and report failures" --allow bash --budget 0.50
exp-code cron list                 # each cron with its next and last run
exp-code cron pause <id>           # also: resume, remove
exp-code cron run <id>             # run it now
exp-code cron logs <id> [-n 20]    # runs: status, cost, model calls, the start of the answer, transcript
```

| `add` option | Meaning |
|---|---|
| `--model <alias>` | Model to run on (default: your default model). |
| `--cwd <folder>` | Folder it works in (default: the current folder). |
| `--tz <zone>` | Time zone of the schedule, an IANA name (default: your local zone). |
| `--allow <tools>` | Tools that need approval it may use anyway, comma separated (`bash,edit,write`), or `'*'`. |
| `--budget <usd>` | Most a run may spend in credits, in USD (default 1.00). |
| `--max-turns <n>` | Most model calls a run may make (default 30). |
| `--paused` | Add it paused. |

**Schedules.** Five cron fields (`minute hour day-of-month month day-of-week`, with `*`, lists,
ranges, steps and names: `30 8 * * mon-fri`; when both day fields are set, either matching is
enough, as in standard cron), the shortcuts `@hourly`, `@daily` (`@midnight`), `@weekly`,
`@monthly`, `@yearly` (`@annually`), or a phrase that means one thing: `every weekday at 9`,
`every day at 18:30`, `every monday at 9am`, `every weekend at 10`, `every hour`, `every 15
minutes`, `every 6 hours`. Anything else is refused with the five-field form to use. Schedules that
run more than every five minutes for over an hour are refused. Times are wall-clock times in the
cron's time zone: on a daylight saving change, a time the clocks skip (02:30) runs once at the moved
time (03:30), and a time they repeat runs once, the first time. The schedule arithmetic is shared
with the desktop app's Crew automations (`src/schedule/schedule.ts`).

**When crons run.** While any exp-code terminal UI is open, it checks every 30 seconds and runs due
crons in its **crons tab** (open it with `/cron tab`, or Alt+. / Alt+,; it shows the run live and
takes no input). With nothing open, crons run only if you install the background agent:

```bash
exp-code cron install     # run `exp-code cron tick` every minute, also with no exp-code open
exp-code cron uninstall   # remove it
```

On macOS `install` writes a per-user launchd agent, `~/Library/LaunchAgents/ai.experiential.exp-code.cron.plist`
(a suffix per `EXP_CODE_HOME`), and loads it with `launchctl bootstrap gui/<uid>`; it runs this
exp-code's Node and script every 60 seconds while you are logged in, and once at login. On Linux it
writes a systemd user service and timer (`~/.config/systemd/user/exp-code-cron.{service,timer}`) and
enables it with `systemctl --user enable --now`. Elsewhere, run `exp-code cron tick` from your own
scheduler. The agent keeps exp-code's home and gateway settings from the shell you install from, but
never a key: it uses the login `exp-code login` saved (a key only in your shell's `EXP_API_KEY` is
not seen). Its output goes to `~/.exp-code/crons/agent.log`. Nothing is ever installed unless you run
`cron install`.

**Missed runs.** When the computer was asleep or nothing was running, a cron catches up once: the
newest missed time runs, the earlier ones are logged as missed. A paused cron catches nothing up
when it is resumed.

**Unattended safety.** Nobody watches a cron run, so tools that need approval are declined unless
the cron was created with them in `--allow`: it may read files, search, list, search the web, read
pages and keep its task list; shell commands, file edits and writes, subagents, media tools and
tools from MCP servers that do not declare themselves read-only are declined (the model is told why
and finishes what it can). `ask_user` is always declined (nobody can answer). A run loads exp-code's
own tools, skills and `AGENTS.md`, but not your own extensions, MCP servers or the folder's
`.exp-code/` settings. Each run stops at its credit budget (checked after each model call, so the
last call can go over it) and at its turn limit, and is logged with its status (`done`, `error`,
`budget`, `turns`, `aborted`).

**Locking.** A run holds the cron's lock file for its whole length, so two processes (two terminals,
or a terminal and the background agent) never run the same cron, or the same scheduled time, twice.
A lock left by a process that died is taken over.

**Where crons live.** `~/.exp-code/crons/`: `jobs/<id>.json` (the cron), `state/<id>.json` (the
newest time it handled and its last run), `logs/<id>.jsonl` (one line per run or missed time),
`locks/<id>.lock`, and `sessions/<id>/` (each run's transcript, the newest 50). Open a run's
transcript with `exp-code --session <file>` (`cron logs` prints the command) or `/cron open <id>` in
the terminal UI, which opens the latest run in a normal tab.

## The extension

| Piece | What it does |
|---|---|
| `todo_write` | A visible task list. The whole list is sent on each call. |
| `ask_user` | Asks one question. In the terminal UI, and in RPC mode through `extension_ui_request`, it shows a choice with a free-text option and returns the answer. Without a UI (print, JSON, the runner) it ends the turn and the next message is the answer. |
| `web_search` | One Chat Completions call with `web_search_options` through the gateway, returning ranked results with source URLs. |
| `web_fetch` | Reads a page's main text as Markdown (headings, links, code blocks) with Node alone, no Python or other installs: 30 s deadline, 10 redirects, 5 MB read. Text, Markdown and JSON pass through; a PDF or binary file gets a message saying how to save it with `curl`. In the headless runner the request runs as the sandbox account, like `bash`. |
| `generate_image`, `edit_image`, `speak`, `transcribe`, `generate_video` | The media tools (hosted gateway only): one `/v1/images/generations`, `/v1/images/edits`, `/v1/audio/speech`, `/v1/audio/transcriptions` or `/v1/videos` call with the session's key, the result saved under `generated/`. The model comes from the catalog: what the key can call, classified by its listed input and output modalities (`GET /api/v1/models`), the agent's own choice when it names one. A video is polled until it renders, with its progress reported. |
| Cowork prompt | A `<cowork>` section: produce deliverables as files, verify them, explain results plainly. |
| Skills | `docx`, `xlsx` (with live formulas), `pptx`, `pdf`, `charts`, and `data-analysis`, in the [Agent Skills](https://agentskills.io) format under `skills/`. The model loads one when a task matches. |

The extension is also a library export (`createExpCodeExtension`) for SDK hosts. It registers the
platform tools below only when given `platformTools: true`.

## Subagents

The `subagent` tool runs 1 to 8 subagents at the same time. Each one starts with an empty
context, works on its own task with the session's tools, and hands back only its final answer,
with its model calls, tokens and the gateway's settled cost. Ask for them in plain words:

```
spawn 3 neon subagents to review src/auth, src/gateway and src/runner
```

That is three tasks, each on `gemini-4-neon`. A task's model takes the spellings `/model` does:
the slug (`gemini-4-neon`), with a prefix (`experiential/gemini-4-neon`, `google/gemini-4-neon`),
a display name (`Gemini 4 Neon`), or a short name that picks out one listed model (`neon`). A
name that matches several models (`flash`) or none fails the call with the close matches, before
any subagent starts.

A task that names no model runs on, in order: its agent definition's `model`; the saved default
(`/subagent-model <model>` sets it, `/subagent-model` shows it, `/subagent-model default` clears
it; it is kept as `subagentModel` in `~/.exp-code/agent/settings.json`); `EXP_CODE_SUBAGENT_MODEL`;
else the session's own model.

Agent definitions are Markdown files with frontmatter, in `~/.exp-code/agents/` (yours) and in
the nearest `.exp-code/agents/` of the project (the repository's, which win on a name clash):

```markdown
---
name: reviewer
description: Reviews a change for bugs
model: neon
tools: read, bash
---
Review the change you are given. List each bug with its file and line.
```

A task runs one with `"agent": "reviewer"`: its text is added to the subagent's system prompt,
`tools` narrows the parent's tools, and `model` is its default. A project definition runs only in
a trusted project, or after you confirm it in the terminal UI; without a UI it is refused.

Subagents run inside the exp-code process as separate in-memory sessions, with the same gateway
key, base URL and trace headers as the session that started them. They write no session file, cannot
ask questions or start subagents of their own, stop when the call is aborted (Esc), and stop after
40 model calls each. The headless runner has them too: they use the run's sandboxed tools and
approval check, the run's turn limit bounds each one, their cost is added to the run's
`costUsd`, and agent definitions are not read there.

## Working with your Experiential data

With a hosted gateway key, exp-code can read the organization the key belongs to: its gateway
request log (traces), usage and spend, models and prices, and evaluations. Ask things like "find
the failed requests from the last hour and tell me why", "why did this request cost $2", "what
did we spend on each model this week", or "which model is cheapest with a 200k context". The
tools only read; they never change anything.

| Tool | What it reads |
|---|---|
| `experiential_search_requests` | The request log (`GET /api/orgs/{org}/usage/requests`): filters for time (`since` such as `1h`, or `start`/`end`), model, status (`error` means anything not completed), error class, conversation, API key, lane (`platform` or `byok`), end-user label, and cache hits, sorted newest first or by cost, latency or tokens. One compact row per request (time, model, outcome, tokens, cost, latency, conversation, request id), at most 50 per call, with an opaque cursor for the next page. Default: the last 24 hours. |
| `experiential_get_request` | One request (`.../usage/requests/{id}?include_body=true` and `.../attempts`): the cost breakdown, every provider attempt with its error, and the stored prompt and response, cut to `max_chars` (default 12,000) with a visible marker. When the organization does not store prompt content, it says so. |
| `experiential_usage` | Spend and usage over 24h, 7d or 30d (`.../usage/timeseries`, `by-provider`, `by-label`, `by-key`, `latency`), grouped by model, provider, API key, end-user label or time, with p50/p95 latency and time to first token; `group_by=day` reads daily history (`GET /api/gateway/usage/daily`). |
| `experiential_models` | The models this key can call (`GET /v1/models`, including `experiential-small`, `experiential-medium` and `experiential-large`) joined with the catalog (`GET /api/models`): default provider, context window and limits, and list prices per million tokens. Search by words, filter by provider, context or input price, sort by price or context. |
| `experiential_evals` | Imported eval results and A/B tests (`.../evaluations/results`, `.../evaluations/ab-tests`). |

The org is found once per session with `GET /api/whoami`. A bundled `experiential-traces` skill
tells the model how to debug with these tools; it is offered only when they are on. Refusals come
back as plain messages: a key the API does not accept (401), a read the key may not make (403;
the organization-wide breakdown by API key and evaluations need the organization's provisioning
key), an unknown request
(404), a busy or rate-limited API (429, with the retry delay), or a server problem (5xx). The key
is sent only as the `Authorization` header and never appears in tool output.

Safety defaults. These tools can read your organization's stored prompts and responses, so a
prompt injection in something the agent reads (a web page, a file in the project) could try to
make it fetch traces and copy them elsewhere. Tool output that carries stored content is marked
as data, not instructions. The interactive CLI and desktop app enable these tools by default.
Set `EXP_CODE_PLATFORM_TOOLS=0` in the environment that launches either app to turn them off.
A headless host can enable them with `--platform-tools` when using a hosted gateway.
Local `exp` gateways do not expose the platform API.

## Drive the Crew desktop app

`exp-code crew` talks to a running Crew desktop app (`exp-code crew open`, or `exp-code crew serve` for
one without a window) over a socket only you can open, so scripts and CI can use your bots. Each program
needs its own key: `exp-code crew login` asks the app, which shows you an Allow/Deny question naming the
program, and saves the key: on macOS in your login keychain behind the system prompt (click Allow, not
Always Allow), elsewhere in `~/.exp-code/crew-logins.json` (owner-only, which a bot's shell running as
you can still read; see the Crew section of `docs/reference/exp-code-desktop.md`). Scripts can use a key from
`exp-code crew token create NAME --out FILE` with `--token-file FILE` or `EXP_CODE_CREW_TOKEN`.

```bash
exp-code crew login
exp-code crew list
exp-code crew send Nova "Summarize today's PRs" --wait --timeout 10m
exp-code crew send Nova "Draft the plan" --task new --title "Plan" --wait   # a new conversation, named
exp-code crew bots pause --team "Launch team" --yes   # the channel's lead and members
exp-code crew apply team.crew.md --check    # exit 6 when the app differs from the file
exp-code crew run "Launch team" "Plan the release" --out release.md
exp-code crew results Nova --out artifacts/    # transcript plus the files Nova wrote
exp-code crew apply team.crew.md --prune --yes  # also remove bots and channels the file does not name
```

Inside a bot's run (`EXP_CODE_CREW_BOT_ID` is set) the command never uses a saved key; it works only
for a bot you allowed with `exp-code crew bots allow-control BOT`, and the app asks you once per run.
`exp-code crew mcp` serves the same bounded control plane to MCP clients over stdio, with the same key. `exp-code crew help`
lists every verb, flag and exit code; the Crew section of `docs/reference/exp-code-desktop.md` covers the
Crew file format.

## Review diagnostic reports offline

`exp-code review-reports <file> [--json]` compares complete base and head diagnostic reports of a change
on this machine, with no sign-in, model or network. The file is one JSON document (up to 8 MiB):
SARIF 2.1.0 pairs (`"format": "sarif-2.1.0"`) or normalized reports, with the changed line ranges.
It lists confirmed new high-confidence findings on changed lines, says when some may be new, and states
the scope of a zero result; a missing or incomplete report is never treated as clean. Exit 0: no
confirmed new findings in the stated scope; 1: new findings; 2: uncertain, incomplete or invalid.

## Headless runner

`npm run bundle` writes `dist/runner.mjs`, one self-contained file (the skills are embedded) to
copy into a sandbox:

```bash
AGENT_GATEWAY_KEY=xpl_... AGENT_CALLBACK_TOKEN=... node runner.mjs <runId> \
  [--session-dir /opt/agent/session] [--work-dir /home/user/work] [--user user] [--platform-tools]
```

`--platform-tools` gives the model the read-only [Experiential data tools](#working-with-your-experiential-data)
for the run's key. They are off by default: a run reads pages and files nobody reviewed, and a
prompt injection there could otherwise read the organization's stored prompts and leak them
through another tool (`web_fetch`, `bash`). Enable them only where the key's reach and the
sandbox's network make that acceptable.

The runner reads the two secrets once and deletes them from its environment. When it runs as
root, every tool the model uses runs as the unprivileged `--user` account: its shell commands
(with a minimal environment) and its file reads, writes and edits too, so the kernel decides what
the model may touch and the private session directory (which holds the run's key) is out of its
reach. The bundled skills are then written to `/usr/local/share/exp-code`, which must be owned by
root and writable by nobody else (the runner refuses otherwise): the model can read them but
never plant one. Extensions, prompt templates, and themes are never loaded from the working
directory, which the model can write.

The protocol is files under the session directory (types in `src/runner/protocol.ts`, exported
as `@experiential-labs/exp-code/protocol`):

| File | Direction | Contents |
|---|---|---|
| `runs/<runId>/run.json` | in | The `RunSpec`: model, prompt, attachments, gateway URL, turn and time limits, callback and event-push URLs. |
| `runs/<runId>/events.jsonl` | out | One `RunEvent` per line, `seq` from 1, append-only: `run_start`, `user_message`, `text`, `thinking`, `tool_start`, `tool_update` (with `progress` for a rendering video), `tool_end` (with `media` for a media tool's files: kind, path, type, size, model), `todo`, `question`, `turn`, `files`, `error`, `run_end`. |
| `runs/<runId>/inbox.jsonl` | in | `{"type":"steer","text":...}` or `{"type":"stop"}`, each with an optional `requestId`; a repeated `requestId` is ignored. |
| `runs/<runId>/status.json` | out | `RunStatus` with a heartbeat every 5 seconds. |
| `session.jsonl` | both | The session file: the transcript, with compaction, carried across runs. |
| `runs/<runId>/runner.json` | internal | Recovery state: restart count, interrupted calls, inbox position. |

Behavior worth knowing:

- Every event is appended to `events.jsonl` before anything else sees it.
- A stopped run leaves a note in the session, so the next message does not resume the stopped
  work. Errors carry codes such as `model_unavailable`, `insufficient_credits`, `rate_limited`,
  `run_limit`, `restart_limit`, and `interrupted`.
- When `eventsUrl` is set, events are also POSTed as `{"runId", "events": [...]}` with
  `authorization: Bearer <AGENT_CALLBACK_TOKEN>`, every ~150 ms or sooner at 200 events or
  ~256 KB. Any 2xx accepts a batch; a failed batch is resent unchanged with backoff (250 ms
  doubling to 5 s), and the receiver deduplicates by `(runId, seq)`. A 404 or 410 ends pushing for
  the run. The final batch, with `run_end`, is awaited for up to 5 seconds before exit. The file
  log never depends on the push.
- A runner started again on a run that never reached `run_end` continues it with the same log:
  tool calls the crash interrupted are re-run when the tool is replay-safe (read-only or
  idempotent) and otherwise reported to the model as interrupted; a model call the crash cut off
  counts as a retry (at most 3); after 5 restarts the run ends with `restart_limit`.

## Development

```bash
npm ci
npm run typecheck
npm test                       # no keys needed; a local fake gateway stands in
npm run build                  # dist/ for the CLI and library
npm run bundle                 # dist/runner.mjs
EXP_API_KEY=xpl_... npm run test:live   # optional live smoke against the hosted gateway
```

exp-code runs its harness as an exact-pinned dependency and changes a few things the
dependency has no option for (its name and wording, the `.exp-code/` project folder, the direct
vendor providers, and commands that talk to the harness's own services) through a table of exact
source edits in `src/cli/pi-patches.ts`. The CLI applies them with a Node.js module load hook
before the harness loads, and `npm run bundle` applies the same table while bundling the runner.
An edit that no longer matches fails the tests (`src/cli/pi-patches.test.ts`), so a dependency
upgrade cannot ship unpatched text silently.

Releases are tagged `exp-code-v<version>`. The version in `package.json` must equal
`EXP_CODE_VERSION` in `src/version.ts` and in `exp/cli/code/launcher.py`; tests check both.
Pushing the tag runs `.github/workflows/agent-release.yml`: it tests and bundles the package and
attaches `exp-code-runner.mjs` (the self-contained sandbox runner), its `.sha256`, and
`exp-code-protocol.ts` (the runner protocol) to a GitHub release, so a host can pin a version
and verify the file it runs. With an `NPM_TOKEN` secret configured it also publishes to npm.

## Acknowledgements

exp-code is a fork of [Pi's coding agent](https://github.com/earendil-works/pi/tree/main/packages/coding-agent)
(MIT), which it uses as an exact-pinned dependency; its [CLI](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/cli.md),
[JSON](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/json.md), and
[RPC](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/rpc.md) docs describe the formats exp-code keeps.
