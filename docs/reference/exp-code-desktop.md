# EXP Code desktop preview

EXP Code desktop is a local Electron interface for the open-source EXP Code agent. Choose a
folder, select a model, and ask the agent to read files, edit code, run commands, or create
documents. The app streams responses and tool activity, previews workspace files, and saves
conversations for continuation after restarting.

This MVP supports macOS and Linux. It runs one conversation at a time and deliberately keeps
its own copy of the chat presentation components. There is no shared web UI package yet.

## Run from a checkout

Install Node.js 22.19 or newer and npm 11 or newer. From the repository root:

```sh
npm --prefix agent ci
npm --prefix agent/desktop ci
node agent/desktop/node_modules/electron/install.js
npm --prefix agent/desktop run dev
```

Use **Sign in** to complete EXP Code's existing browser approval flow, or reuse a saved
`exp-code login`. The desktop main process reads the same credential file as the CLI. It
does not send the key to the chat renderer or use an operating-system credential store.
An environment key takes precedence over saved browser sign-in, just as in the CLI.

To use an already running local Experiential gateway, launch the app with its virtual key:

```sh
EXP_CODE_GATEWAY=local EXP_CODE_BASE_URL=http://127.0.0.1:8000/v1 \
  EXP_GATEWAY_KEY=your-local-gateway-key npm --prefix agent/desktop start
```

The port above is an example; use your gateway's actual URL. The app does not start a gateway
or download model weights. Model requests use the configured gateway, which can be remote.
Prompts and the context the agent reads are sent to that gateway. Local tool execution does
not mean offline inference.

## Local execution and storage

- The Electron main process launches the bundled headless EXP Code runner as a child process.
  A packaged app includes its Node runtime; users do not need a separate Node or EXP Code install.
- The selected folder is the runner's working directory. Commands execute with the user's
  permissions, without an OS sandbox or per-command approval dialog. They can access files
  outside that folder and use the network. Choose a trusted workspace and review changes.
- Each send is limited to 60 agent turns and 30 minutes. **Stop** requests cancellation, with
  process termination as a fallback. Closing the app stops its active run. Loss of the host's
  IPC connection also interrupts the runner after a crash or force-quit. Recovery waits for
  a surviving runner to exit before another run can write that session. An interrupted run
  is marked in history on the next launch; commands are never replayed
  automatically. Independently detached or daemonized programs may require manual cleanup.
- Conversations, run logs, and agent context are saved under Electron's `userData` directory
  in `conversations/`. On macOS this is normally `~/Library/Application Support/EXP Code`;
  on Linux it is normally `~/.config/EXP Code`. `EXP_CODE_DESKTOP_DATA` overrides the app's
  data directory for isolated tests. `EXP_CODE_HOME` controls the existing CLI configuration.
- These local files contain conversation and tool output in plaintext, with restrictive file
  permissions. There is no conversation synchronization, telemetry integration, or remote
  execution service in this application.
- The renderer has no Node integration or general-purpose filesystem, network, or shell API.
  A small preload bridge exposes conversation actions and bounded previews. Preview paths
  must resolve inside the selected folder. HTML is shown as text, and Markdown does not load
  remote images or execute scripts. Clicked HTTP(S) links open in the user's browser.

## Build an application

```sh
npm --prefix agent/desktop run package
```

The application is written to `agent/desktop/out/` for the current OS and CPU architecture.
Only the built app, runner, and license notices are staged. No source checkout, environment
files, credentials, or development dependencies are packaged. Builds are unsigned previews;
there is no notarization, installer, automatic updater, or release publishing workflow.
Windows support is deferred until process cleanup and packaging are verified there.

The renderer lives in `agent/desktop/src/renderer/`, the Electron host in
`agent/desktop/src/main/`, and the narrow IPC contract in `agent/desktop/src/shared.ts`.
The runner, authentication, gateway selection, and model discovery are reused from `agent/src/`.
Changes to chat presentation currently belong in this copy independently of other clients.

## Verification

```sh
npm --prefix agent/desktop run build
npm --prefix agent/desktop run typecheck
npm --prefix agent/desktop test
npm --prefix agent/desktop run test:e2e
```

Linux GUI tests need a display, for example `xvfb-run --auto-servernum npm --prefix
agent/desktop run test:e2e`. CI exercises both development and packaged apps on macOS and
Linux. Tests use an isolated temporary home and a local fake gateway with the real bundled
agent: no customer credentials or paid model requests are needed. They cover file writes,
saved context, restart, cancellation, forced host termination, large-log recovery, error
handling, and the renderer/preview boundaries.
Browser account approval is reused from the CLI and is not exercised against a live account
by these tests.

The MVP does not include cloud conversation import, attachments, a terminal emulator,
multiple concurrent runs, worktree management, or a shared package for other clients.
