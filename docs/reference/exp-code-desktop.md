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

Use **Sign in with Experiential** to approve access in your browser at
`https://platform.experientiallabs.ai`. The app verifies and saves the returned key, then
loads models from the remote gateway at `https://api.experientiallabs.ai/v1`. **Switch account**
replaces the desktop login after successful approval and verification. Sending is disabled
while switching accounts. Cancelling verification leaves the previous login intact.

The desktop main process protects saved credentials with Electron's OS encryption: Keychain
on macOS, or a supported system secret store on Linux. Only ciphertext is written to
`login.enc` in the app's data directory. If protected storage is unavailable, saving fails;
the app never falls back to plaintext. Desktop sign-in is separate from CLI sign-in and does
not read or write the CLI credential file. Keys never enter the chat renderer.

Desktop sign-in and inference ignore CLI gateway selection and key environment variables,
so local CLI settings cannot redirect the app or override an account switch. A saved key
verified against another gateway is not reused. For development, explicit
`EXP_CODE_DESKTOP_GATEWAY_URL` and `EXP_CODE_DESKTOP_PLATFORM_URL` overrides select a matching
gateway and approval service; these are also used with isolated test fixtures.

The app does not start a gateway or download model weights. Prompts and the context the
agent reads are sent to the remote gateway. Local tool execution does not mean offline inference.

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
- Displayed history is limited to 32 MiB and 20,000 events per conversation, prioritizing recent
  turns. Omitted turns retain their position with a notice; full logs remain on disk.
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
Unsigned macOS builds may prompt again for Keychain access after an update. Consistent code
signing is required before distribution beyond this preview.

The UI uses green accents, neutral surfaces, and bundled Geist fonts. The original
Experiential vector logo in `agent/desktop/assets/experiential.svg` supplies every in-app
brand mark and the generated macOS and Linux application icons. Fonts and logos load locally.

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
handling, and the renderer/preview boundaries. Sign-in tests exercise the real loopback
handoff, state validation, cancellation, account switching, and encrypted persistence with a
simulated browser approval, test encryption provider, and test gateway. They also verify
packaged icons and font loading. These tests do not exercise live account approval or a user's
OS key store.

The MVP does not include cloud conversation import, attachments, a terminal emulator,
multiple concurrent runs, worktree management, or a shared package for other clients.
