# EXP Code desktop

EXP Code desktop is a local Electron interface for the open-source EXP Code agent. Choose a
folder, select a model, and ask the agent to read files, edit code, run commands, or create
documents. The app streams responses and tool activity, previews workspace files, and saves
conversations for continuation after restarting.

The initial desktop release targets Apple Silicon macOS and Linux x64. The app runs one
conversation at a time and includes the agent and its Node runtime.

## Download and install

**[Browse desktop releases](https://github.com/experientiallabs/experiential/releases?q=EXP+Code+desktop&expanded=true)**

Choose a desktop release and use its platform download table:

| Platform | Recommended download | Alternative |
| --- | --- | --- |
| macOS, Apple Silicon | `EXP-Code-<version>-macos-arm64.dmg` | `.zip` |
| Linux, Debian/Ubuntu x64 | `EXP-Code-<version>-linux-x64.deb` | `.AppImage` |
| Other Linux x64 desktops | `EXP-Code-<version>-linux-x64.AppImage` | See the requirements below. |

You do not need to clone the repository or install Node.js or Python to launch the app.
Download the installer and its matching `.sha256` file. Desktop releases are tagged
`exp-code-desktop-v<version>`; the repository also publishes separate CLI and Python releases.
From the download directory, verify it with `shasum -a 256 -c <file>.sha256` on macOS or
`sha256sum -c <file>.sha256` on Linux.

- On Apple Silicon macOS, open the DMG and drag **EXP Code** into Applications. The ZIP
  contains the same app for users who prefer an archive.
- On Debian or Ubuntu x64, install the `.deb` with `sudo apt install ./<file>.deb`.
  This installs the desktop launcher and resolves declared system dependencies. CI tests
  the extracted package on Ubuntu 22.04; it does not exercise an elevated system install.
- On Linux x64, make the AppImage executable with `chmod +x <file>.AppImage`, then open it.
  It requires a graphical desktop and FUSE 2 support. Where FUSE is unavailable, extract
  with `./<file>.AppImage --appimage-extract` and run `./squashfs-root/AppRun`.
  The desktop must allow Chromium's sandbox. The app refuses launchers that disable it;
  disabling the sandbox is not an installation step.
- Linux sign-in requires an unlocked GNOME Secret Service or KWallet backend. Bash must be
  installed for local commands. Project-specific tools such as Git, Python, or compilers
  remain the user's responsibility on either OS.

Updates are manual: quit the app and install the newer release. The application data and
encrypted login are stored outside the app bundle. There is no automatic updater yet.

## Sign in and start working

1. Open **EXP Code** from Applications on macOS or your application launcher on Linux.
2. Sign in on the Experiential platform in the app window. Select **Chat** in the
   sidebar if you land on another page.
3. In **Chat**, confirm the organization shown by **Connect Chat**, choose a folder,
   select a model, and send your first message.

The sidebar, account menu, appearance, and platform pages come from the live website.
Select **Models** or **Usage** to open the usual page. Select **Chat** to return to
EXP Code with the same folder, conversation, draft, and running task. **Conversation
history** in Chat reopens earlier local conversations. Command+1 on macOS or Ctrl+1 on
Linux opens Chat. Command+2 or Ctrl+2 returns to the last platform page. F6 moves
keyboard focus between Chat and the sidebar. The View menu also provides Back and Forward.

The platform session determines Chat's account and organization. Connecting Chat
creates a 30-day member key for the remote gateway. Choose **Sign out** in the
sidebar account menu to revoke the device key and sign out of this installation. To switch
accounts, sign out, sign in with the other account, and connect Chat again.
**Account → Sign out of this device** in the application menu also works when the
site is unavailable. Signing out or changing organizations stops the previous
account's running task. An organization change requires a new connection. If the
platform cannot confirm revocation, the app tells you to revoke the EXP Code Desktop
key in the original organization’s **API Keys**.
Local conversations are grouped by account and organization. When upgrading from 0.1.0,
sign in again, choose your folder, and start a conversation. Earlier histories are stored in
the original `conversations/` directory. New histories use `conversations/by-account/`.

The desktop main process protects saved credentials with Electron's OS encryption: Keychain
on macOS, or a supported system secret store on Linux. Only ciphertext is written to
`login.enc` in the app's data directory. If protected storage is unavailable, saving fails;
the app never falls back to plaintext. Desktop sign-in is separate from CLI sign-in and does
not read or write the CLI credential file. The website has an isolated browser session and
receives no desktop bridge. The main process verifies the key at the gateway and provides
it only to the bundled runner. Neither web view receives it.

Desktop sign-in and inference ignore CLI gateway selection and key environment variables,
so local CLI settings cannot redirect the app or override an account switch. A saved key
verified against another gateway is not reused. For development, explicit
`EXP_CODE_DESKTOP_GATEWAY_URL` and `EXP_CODE_DESKTOP_PLATFORM_URL` overrides select a matching
gateway and platform. Use HTTPS, or HTTP on loopback for local development.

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
  remote images or execute scripts. Clicked HTTP(S) links copy their URL for the user to
  open in a browser; model output cannot ask the app to launch an external URL.

## Run from a checkout

Install Node.js 22.19 or newer and npm 11 or newer. From the repository root:

```sh
npm --prefix agent ci
npm --prefix agent/desktop ci
node agent/desktop/node_modules/electron/install.js
npm --prefix agent/desktop run dev
```

## Build an application

```sh
npm --prefix agent/desktop run package
```

Build natively on Apple Silicon macOS or Linux x64. The unpacked application is written to
`agent/desktop/out/mac-arm64/EXP Code.app` or `agent/desktop/out/linux-unpacked/`.
Only the built app, runner, and license notices are staged. No source checkout, environment
files, credentials, or development dependencies are packaged. This command makes an unsigned
preview without consulting signing identities in the developer's Keychain.

To make installers and SHA-256 checksums:

```sh
npm --prefix agent/desktop run make
npm --prefix agent/desktop run test:installers
```

The output directory is replaced on each package build. macOS produces
`EXP-Code-<version>-macos-arm64.dmg` and `.zip`; Linux produces
`EXP-Code-<version>-linux-x64.AppImage` and `.deb`. Each has an adjacent `.sha256` file.
Linux installer tests need a display: use `xvfb-run --auto-servernum npm --prefix
agent/desktop run test:installers`. They extract both formats into temporary directories and
run the complete desktop tests from each copy, including the bundled local runner. Tests
also check the packaged version, architecture, original logo, and absence of dependency or
checkout directories. On macOS the DMG is mounted read-only, copied, and unmounted first.

PR CI produces unsigned previews as short-lived Actions artifacts. These are for testing.
Unsigned macOS builds may prompt again for Keychain access after an update; public macOS
releases require a consistent Developer ID signature and notarization. The supported installer targets are Apple Silicon macOS
and Linux x64.

## Prepare a GitHub release

`.github/workflows/desktop-release.yml` runs only by manual dispatch from `main`. A merge or
tag push cannot publish a desktop release. The workflow resolves an existing desktop tag,
requires its commit to be reachable from `main`, and checks that the tag's version matches
`agent/desktop/package.json` at that commit. Both platforms build the resolved commit.

Before the first signed build, configure a GitHub environment named `desktop-release` with
required human reviewers and deployment branches restricted to `main`. Store these secrets
there, never in the repository or release assets:

| Secret | Value |
| --- | --- |
| `MAC_CSC_LINK` | Base64-encoded Developer ID Application certificate and private key exported as a password-protected `.p12`. |
| `MAC_CSC_KEY_PASSWORD` | Password for that `.p12`. |
| `APPLE_API_KEY` | Contents of the App Store Connect `.p8` API key used for notarization. |
| `APPLE_API_KEY_ID` | That key's identifier. |
| `APPLE_API_ISSUER` | Its App Store Connect issuer identifier. |

The certificate is imported into an ephemeral CI Keychain by the build tool. The notarization
key is written only to the runner's temporary directory with mode `0600` and removed on exit.
PR builds receive none of these credentials. Protect the `exp-code-desktop-v*` tag namespace
against unauthorized creation, updates, and deletion through a repository ruleset.

1. Merge the reviewed release changes, including the intended version in both desktop
   `package.json` and `package-lock.json`, and confirm main's CI passes.
2. Create the matching `exp-code-desktop-v<version>` tag on that reviewed main commit.
3. Dispatch **desktop-release** on `main` with that tag and approve the protected environment.
4. Review the resulting **draft** GitHub release. It contains four installers, four checksums,
   and installation notes identifying the source commit. Download and check the intended
   installation flow before approving publication.
5. Publish the draft only after explicit human approval for that version. Its platform table
   links directly to the versioned installers and checksums. The README and this guide link
   to the desktop-only release list, so subsequent desktop releases need no URL changes.
   Keep the release out of the repository's overall **Latest** designation, which is shared
   with the other distributions.

The macOS job requires signing credentials, signs with hardened runtime, notarizes and staples
the app, then checks the signature, Gatekeeper assessment, and stapled ticket in both installer
copies. The Linux job builds and exercises both installer formats. Only the final draft job
has repository write permission; it verifies all checksums and refuses a changed tag. The
workflow always creates a draft and never publishes it, changes an existing release, or
creates a tag. A rerun cannot overwrite an existing draft or published release. If draft
creation was interrupted, inspect the existing draft before explicitly removing it and retrying.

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
handling, and file preview permissions. The sidebar scenarios check the Chat outlet after
collapse, page changes, appearance changes, and account menus. Sign-in tests use the
embedded website session, account and organization switches, encrypted persistence,
and sign-out during a run. Tests also verify packaged icons and font loading. The suite
uses a test encryption provider instead of a personal OS credential store.

The MVP does not include cloud conversation import, attachments, a terminal emulator,
multiple concurrent runs, worktree management, or a shared package for other clients.
