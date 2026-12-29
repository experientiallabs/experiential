# exp-code desktop

The exp-code desktop app runs the open-source coding agent locally. Start a chat in a
temporary folder or open a project, select a model, and ask the agent to read files, edit code, run commands, or create
documents. The app streams responses and tool activity, previews workspace files, and saves
conversations for continuation after restarting.

The initial desktop release targets Apple Silicon macOS and Linux x64. The app runs one
conversation at a time and includes the agent and its Node runtime.

## Download and install

**[Browse desktop releases](https://github.com/experientiallabs/experiential/releases?q=desktop&expanded=true)**

Choose a desktop release and use its platform download table:

| Platform | Recommended download | Alternative |
| --- | --- | --- |
| macOS, Apple Silicon | Disk image (`.dmg`) | `.zip` |
| Linux, Debian/Ubuntu x64 | Debian package (`.deb`) | `.AppImage` |
| Other Linux x64 desktops | `.AppImage` | See the requirements below. |

You do not need to clone the repository or install Node.js or Python to launch the app.
Download the installer and its matching `.sha256` file. Desktop releases are tagged
`exp-code-desktop-v<version>`; the repository also publishes separate CLI and Python releases.
From the download directory, verify it with `shasum -a 256 -c <file>.sha256` on macOS or
`sha256sum -c <file>.sha256` on Linux.

- On Apple Silicon macOS, open the DMG and drag **Exp Desktop** (`Exp Desktop.app`) into Applications. The ZIP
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
encrypted login are stored outside the app bundle, so every release reads the same
conversations, settings and sign-in.

Exp Desktop was named exp-code desktop before 0.2.0. From 0.2.1 the macOS bundle is
`Exp Desktop.app`, so the menu bar ("About Exp Desktop", "Quit Exp Desktop") and the Dock read
Exp Desktop. Earlier releases installed `exp-code.app` (or `EXP Code.app` before that), and the new
bundle lands beside it instead of replacing it. Upgrading keeps your conversations, settings and
sign-in: the application ID, release file names and data folder are unchanged. Once Exp Desktop
opens, you can delete the old `exp-code.app` (or `EXP Code.app`) from Applications; the first time
Exp Desktop finds one there it says so once, and it never removes it for you. If you kept the old
app in the Dock, remove that icon and add Exp Desktop. Old and new bundles share one profile and
never run at the same time: opening one while the other runs brings the running window forward.
On Linux the package name (`exp-code-desktop`), install folder and launcher are unchanged. The
command-line agent is still `exp-code`.

The app speaks your computer's language: English, German, Spanish, French, Italian, Brazilian
Portuguese, Polish, Turkish, Russian, Ukrainian, Persian (laid out right to left), Hindi, Thai,
Vietnamese, Indonesian, Japanese, Korean, and Simplified and Traditional Chinese. Other languages
show English.

## Sign in and start working

Open **Settings** from your account menu, with the settings icon when signed out, or with
**Cmd+,** (**Ctrl+,** on Linux). Settings lists its sections on the left: **General**
(appearance and browser access), **Account** (who is signed in, the gateway connection,
your credit balance, and **Switch account**), **Connectors**, **Skills**, **Archived
conversations**, and **About** (version and open-source notices). Press Esc, choose the
close button, or click outside the sheet to close it.
Under **General → Appearance**, choose **System**, **Light**, or **Dark**. System follows your
computer's appearance. The app remembers your choice after a restart.

1. Open **exp-code** from Applications on macOS or your application launcher on Linux.
2. Choose **Sign in with Experiential** and approve access in your browser.
3. Send your first message, or click **+** beside **Projects** to work in an existing folder.

The **+** beside **Projects** opens the folder picker. Picking a folder opens its
latest conversation or a draft if you haven't started one there. The **+** beside
a folder name opens that project's draft. Switching away hides the **New conversation**
row. Click **+** again to resume typing, even after restarting the app. Each project
keeps its own unsent prompt, and **Chats** has a separate draft. Sending the first
message saves the conversation in the sidebar. Choose the **Files** tab in the right panel to see files from a run.

A new conversation opens on a screen that greets you by first name when the signed-in account
carries one (an address like `ada.lovelace@` or a name you told Crew's bots under **About you**,
never a guess from initials or a role mailbox) and suggests work from facts read locally, with no
network or model call: in a project, its git branch and uncommitted changes, its test command
(`package.json` scripts, `pyproject.toml`, a `Makefile` test target, Cargo, Go), whether it has a
README, and the latest conversation there to pick up; in **Chats**, recent chats. The app runs one
short `git status` (at most 1.5 seconds) and only with a git that does not need installing.

While a turn runs the message box stays open, as in the exp-code CLI. **Enter** sends your message
into the running turn: the agent reads it at its next step, and the transcript shows it as
**Sent mid-turn**. A message that arrives as the turn is finishing, too late for it to read, is
queued to start after the turn instead. **Tab**, **Alt+Enter** or **⌘/Ctrl+Enter** queues it to start after the turn;
queued messages show at the top of the message box, where you can edit, delete or send one into
the turn now. Several queued messages start together as one turn. **Esc** in an empty box stops
the turn, and a stopped turn keeps its queue until you send again or choose **Send next**. The
send button becomes **Stop** only while the box is empty. Crew's chat uses the same keys.

A turn that ends early says how in one line under the reply: stopped, cut short at the length
limit, out of credits (with **Open Credits**), refused, or failed with a plain cause and the raw
error behind **Details**. The latest failed turn offers **Retry**, which runs the same message
again on the transcript as it stood before that turn, followed by any messages you sent into the
turn, so the model reads each once; when the
model is unavailable or the request is too large, **Switch model** offers the others. What a reply
cost shows in credits beside the model's name when you hover over it.

A tool request that needs your approval appears in the conversation, under the turn that asked,
with the command, file or page it touches on its own line. The message box stays open while it
waits; typing steers the turn. A request that sends something out of this computer (a connector
write that posts or sends) or writes outside the chat's folder is asked every time and answered
only with **Allow once** or **Decline**; no chat or saved grant covers it. Other tools offer
**Allow for this chat**, and a connector's tools also **Always allow in this conversation**, which is saved
and holds until the server's address, command, arguments, or the names of its headers or variables
change. Saved choices are listed under each connector in Settings with **Remove**. What a connector, an MCP
server or `web_fetch` returns reaches the model wrapped as untrusted data, with a line telling the
model not to follow instructions inside it; the transcript shows the plain result. Credential-shaped
text (API keys, tokens, private keys) is removed from the run's event log before it is saved or
shown.

### Skills

The right panel opens on **Skills**, including before sign-in. **Coding** appears first. Its
**CI runner migration** skill by Silen Naihin estimates GitHub Actions costs and helps plan a move
to self-hosted AWS runners. **Document processing** contains Charts, Data analysis, PDF,
Presentations, Spreadsheets, and Word documents. [Read the bundled skills](../../agent/skills).

Click a category heading to collapse or expand its skill buttons. Categories start expanded.
exp-code remembers each choice on this device.

Sign in with Experiential to run a skill. Hover over a skill button or focus it with the
keyboard to read its description. Click the button or press Enter to run the skill
in the current conversation with its history, folder, and model. A message in the composer
goes with the skill; a skill whose instructions say `{input}` takes that message there instead. Launching from a project draft starts the conversation in that project. Without a project, the skill starts a temporary chat.

Open **Manage** and choose **Add skill** to write instructions or import a self-contained `SKILL.md` file.
Set **Category** when adding or editing a skill. Skills without a category appear under **Uncategorized**.
Choose **This chat** to keep the skill with one conversation or **All chats** to make
it available across this desktop installation. Import copies the name, description, Markdown
instructions and any recognized category. In **Manage**, open a saved skill by name to edit or delete it. Built-in
skills can be opened to read their instructions. Deleting a conversation also removes
the skills saved to that chat. If a name is shared, its button runs the chat copy first,
then the app-wide copy, then the built-in. **Manage** lists each copy.

![Coding above Document processing on the Skills tab](../../assets/desktop-skills/bundled-skills.png)

[Full window with custom skills](../../assets/desktop-skills/01-skill-library.png) ·
[Skill editor](../../assets/desktop-skills/02-skill-editor.png) ·
[Collapsed category](../../assets/desktop-skills/skills-tiles.png) ·
[Hover description](../../assets/desktop-skills/skills-tiles-hover.png) ·
[Running a skill in chat](../../assets/desktop-skills/03-running-in-chat.png) ·
[Files tab](../../assets/desktop-skills/04-workspace-files.png)

### Chats and projects

Click the compose icon beside **Chats**, or send the first message with no conversation
selected, to work without opening a project. Sending the first message creates a
private working folder in the system temporary directory for that chat. These
conversations appear under **Chats**. Their
transcripts survive app restarts and system temp cleanup. If the system clears a
working folder, exp-code creates an empty one for the next turn. Copy files you
want to keep to a permanent location. Archiving keeps this folder. Confirming
deletion removes the chat and its temporary files.

To continue a conversation in a new session, open its **…** menu and choose **Fork**.
The app selects the copy directly below the conversation you forked. Forks take the
next number after the highest existing version in that project or the standalone **Chats** list, such as
`Notes (1)`, `Notes (2)`, and `Notes (3)`. Each copy inherits the saved conversation
up to that point. Later messages and deletion affect only the session you choose.
Project forks share the project folder. Standalone forks start in a fresh, empty
temporary folder.

Drag a saved project conversation to the top or bottom half of another row to move
it above or below that conversation. A line marks the drop position. You can also
focus a row and press Option+↑ or Option+↓ on macOS, or Alt+↑ or Alt+↓ on Linux.
The project keeps your ordering when you reopen exp-code.

Drag a conversation to **Archive** to hide it from its project. Click your account at the bottom of the sidebar,
then choose **Settings → Archived conversations** to browse the archive and restore or delete a conversation.
Dragging to **Delete** asks for confirmation before permanently
removing the local thread, its transcript, and run logs. Project files stay in
place. The **…** button beside each conversation offers the same actions by
keyboard or mouse. Finish or stop a running conversation before moving it.

Drag the divider beside **Conversations** or the **Skills** and **Files** tabs to resize that sidebar.
Drag it to the outside edge to collapse it, or use the header buttons to hide and reopen
either sidebar at its previous width. With a divider focused, use the left and right arrow
keys to resize it or press **Home** to collapse it.

Use **Sign in with Experiential** to approve access in your browser at
`https://platform.experientiallabs.ai`. The app verifies and saves the returned key, then
loads models from the remote gateway at `https://api.experientiallabs.ai/v1`. Click the account in the sidebar to open **Settings** or **Switch account**.
New browser approvals can display the approving member’s email. Older logins use the workspace
name when the gateway supplies it. Switching accounts replaces the desktop login after successful approval and verification. Sending is disabled
while switching accounts. Cancelling verification leaves the previous login intact.

In chat, ask “Why did this request fail?” or “Which model cost the most this week?”
exp-code enables the CLI’s read-only Experiential tools by default. They use your signed-in
key to look up gateway requests, usage, and model pricing on demand. Request details can
include your organization’s retained prompts and responses. Eval results and blind A/B runs
require a provisioning key with Evals access. To turn these tools off, launch the app with
`EXP_CODE_PLATFORM_TOOLS=0`.

The sidebar shows the workspace’s daily plan usage. It uses the shared token
allowance or the daily credit allowance shown on the platform Credits page. Hover
over the meter for the amount used and the limit. Plans with individual model
limits only show **No shared daily limit**. If the gateway omits the counter, **View on Credits** opens the website.
The picker and sidebar share the same credits response. Click through for model limits and reset times.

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

Open the model picker in the composer to search the models your key can call.
exp-code loads the catalog at startup and saves it locally for the current login.
On later launches your saved list opens immediately. New models, prices, and
offers appear in place as the gateway responds. The app checks again every five
minutes while it is open. **Refresh connection** checks immediately.
The picker uses the signed-in workspace’s catalog prices. The model in use opens the list in
its own **Current** row, with the model an alias serves now (an alias such as `experiential-large` shows
that model's name, read from the gateway's callable listing), and the highlight starts on it.
Featured offers follow. **Promotional** shows all callable models covered by a discount or free
allowance for that workspace, including offers outside the featured list. Beside the context window, three slash-separated prices show
input, output, and cache reads in USD per million tokens, rounded to the nearest
cent. These prices include applicable discounts. Hover over them for exact amounts
and labels. A dash marks an unpublished rate. Select a row or use the arrow keys
and Enter. A `:free` row sends that exact model ID.

The app does not start a gateway or download model weights. Prompts and the context the
agent reads are sent to the remote gateway. Local tool execution does not mean offline inference.

### Cloud sessions (early access)

A cloud session is an agent that runs on a machine Experiential operates, with one conversation,
so it keeps working while this computer sleeps. Both variants show cloud sessions only when the
signed-in account has early access (`GET /api/cloud-agents/capabilities` answers `enabled: true`;
a 404 reads as disabled). Everything else stays hidden: no group, no menu item, no command.

- **Classic**: a **Cloud** group under Chats lists the sessions with a cloud mark and the
  machine's state (Sleeping, Waking up, Running, Working, Kept on, Turned off). **+** makes a new one
  (name, what it should do, On demand / Always on / On a schedule, and the model, preset to the
  catalog's recommended one and named by its display name; the list is every page of `GET /api/models`
  narrowed to chat models that call tools and that the platform admits for agents). After **Keep on** the
  state reads Waking up until the machine runs, and a turn the schedule starts appears in the open chat
  by itself. The chat is the same turn view as a local chat, without a terminal:
  Enter steers a working turn, Stop stops it. The session's menu has Keep on (never sleeps, billed
  every minute), Schedule (every N minutes, or daily, weekdays, weekly or a cron line at a time in a
  time zone; the next run and the last run's outcome, skipped reasons included, in plain words),
  Usage (cloud machine minutes and model spend, in credits), Turn off, Rename and Delete.
- **Crew**: a bot can be a cloud bot. "New cloud bot…" (the sidebar's **+** menu and ⌘K) makes one;
  a bot's menu, More, "Move to cloud…" moves an existing bot, carrying its name, model, persona and
  memory file, and sending its recent conversation as the first message (the API cannot seed a
  conversation yet). A cloud bot keeps its row with a cloud mark and its state, and opens the cloud
  chat with a cloud header (no call, folder or other local actions) and a cloud panel (state, Keep
  on, schedule with its next and last run, usage in credits, the session's menu); schedules use the
  automation editor's Repeat fields. Cloud agents no bot stands for (made in the classic app or on
  another device) are listed under **Cloud** in the sidebar, each one **Add** away from the roster; a
  bot whose agent was deleted elsewhere is marked as deleted in the cloud on its row and offers to
  become a local bot again or to be removed. Removing the bot deletes
  its cloud agent once the removal is final (after the undo window).
- **Cloud bots never run on this computer.** A message that reaches one another way (an automation,
  the Bot API, a thread) is sent to its cloud machine. Other bots ask it with the `cloud_bot_ask`
  tool, which runs its turn in the cloud and returns its answer; it is never a local teammate. A
  cloud bot cannot be in a channel yet (a channel's rounds run here): adding one is refused with a
  one-line reason, and Move to cloud asks first to take the bot out of its channels.
- Create actions show only when the key may create (`canCreate`); the list always shows. With a
  price per container minute, the create dialog, Keep on and the schedule say "about N credits a
  minute while running", and "sleeps after N minutes idle" from `idleStopSeconds`.
- **Files**: a session's workspace lives on its machine, and reading it wakes a sleeping machine
  (billed), so nothing is read until the person opens Files (the classic session menu, the Crew
  panel's Files tab). Browse, preview text or a picture, and download; every copy is checked against
  its sha256 before it is shown or saved; a saved file leaves one line saying where, with Show in
  folder. A finished turn's files card (the one local turns show)
  lists what it wrote, and file paths under the agent's `workspaceRoot` open Files at that file;
  paths outside it stay plain text.
- **Card verification**: when the organization has no verified card, every create action leads to
  one step, "Verify a card to create cloud agents.", which opens `<platform>/credits?add-card=1`
  and reads capabilities again when the window regains focus.
- **First run**: "How do you want to start?" offers "Make a cloud agent" with early access.

The app uses the signed-in member's key (`Bearer xpl_...`); the key and every stream stay in the
main process (`main/cloud-sessions.ts`), and the window reaches them through
`window.desktop.cloud`. A key that acts for no member answers `key_has_no_owner`: the app says to
sign in again, which mints the member's own key. Run event streams resume after the edge's
100-second bound with `Last-Event-ID`, silently. `EXP_CODE_DESKTOP_CLOUD_ORIGIN` points the app at
another platform origin (tests use the fake server `agent/src/testing/fake-cloud-agents.ts`). The
typed client is `agent/src/platform/cloud-agents.ts`, shared with the CLI.

### Use a browser from chat

Open the account menu in exp-code, turn on **Settings → General → Browser access**, and choose **Get the Chrome extension**.
Install Microsoft's [Playwright Extension](https://chromewebstore.google.com/detail/playwright-extension/mmlmfjhmonkocbjadbfplnigmagldckm)
in the Chrome profile you want to share. If you use several profiles, use that profile most recently before connecting.

Ask a chat to use Chrome. Choose **Allow for this chat** in exp-code, then pick tabs on the extension's approval page in Chrome and click **Allow**.
You can also start with an empty selection. Chrome creates a colored group named for the chat. A second chat gets its own group.

Drag an existing tab into the chat's group to share it, or drag it out to withdraw it. The agent can open background tabs in its group.
You can type, click, navigate, or sign in directly on those same pages. The selected model receives shared tab titles, sites, and page content the agent reads.
Use **Take control** in the chat to disconnect and keep your tabs open. Turning off **Browser access** disconnects every chat.
Each new chat or app restart requires fresh approval. Browser access starts off.

### Crew: a team of bots

Crew is a second view of the same app: a roster of bots in a chat app, started with
`EXP_CODE_DESKTOP_VARIANT=crew`. Everything it does is described in
[Exp Desktop Crew](./exp-code-desktop-crew.md).

## Connectors

Open your account menu and choose **Settings → Connectors**. The directory lists GitHub, Slack, and the hosted MCP servers of services such as Linear, Notion, Sentry, Atlassian, Stripe, Supabase, Cloudflare, and GitLab. Search by name or filter by category, then choose **Connect** and authorize exp-code in your browser. GitHub shows a short device code in Settings. When you return, the connector moves to **Connected** and shows your GitHub login, your Slack workspace and user, or the server it signed in to. A few documentation servers, such as DeepWiki and Microsoft Learn, need no sign-in and connect at once.

### Your MCP servers

Under **Your MCP servers**, choose **Add custom connector** and paste what the server's guide gives you: its URL, a `claude mcp add` or `add-json` line, an `npx`, `uvx`, `docker run` or `node` command, or an `mcpServers` (or VS Code `servers`) block, including several servers at once. **Edit details** shows every field: a name, **Run a command** (command, arguments one per line, or a JSON list when an argument is empty, has surrounding spaces or spans lines, so pasted arguments are kept exactly; environment variables) or **Connect to a URL** (Streamable HTTP or the older SSE, plus headers), a call time limit of 1 to 60 minutes (one minute unless set), a result size limit (40,000 characters unless set; 0 never trims), and an optional sign-in app (client ID, secret, scopes, redirect URI) for servers that do not allow dynamic registration. A header that carries a credential (Authorization, an API key, a token, a cookie) means the server authenticates with your headers; other headers, such as a tenant or routing id, are sent alongside the server's own browser sign-in.

- A command server starts with only the variables you give it plus a minimal `PATH` and `HOME`; the app's own settings and gateway key never reach it, and names starting with `EXP_`, `AGENT_` or `ELECTRON_` are refused. Its error output is never shown.
- Header and variable values are stored encrypted and never shown again; a saved one left blank on **Edit** is kept. A key typed among the arguments (`--token abc`, `--api-key=abc`, or anything shaped like a key) moves into a variable of its own, named after its flag, and the argument keeps `${TOKEN}`, filled in only when the server starts; an import does the same and asks for that variable. An import keeps other variable values (a port, a folder) and blanks only key-shaped ones. `$VARIABLE`, `<token>` and `YOUR_API_KEY` placeholders are never saved as written.
- A new server is tested (started or connected, tools listed) and turns on once it answers, showing its tool count. If the test fails it stays **saved but off** with the reason and **Try again**; a 401 or 403 to its keys offers **Fix the keys**. The switch on each row turns a server off (it is never started) or on (tested first). Command servers that are on are checked again in the background (failed ones every 30 minutes, all every 6 hours).
- A server brought in by an import arrives off with its key values left out. **Brought in** says per server whether it **Needs a key** or **Needs a sign-in**; **Connect** asks for exactly the missing header or variable values in that row (or signs in) and says **Connected** once it answers. Later, its row in Settings says "Needs Authorization to start." with **Add the key**. For an `Authorization` header you can paste only the key: the `Bearer` scheme is added.
- A server that signs you in through the browser (or a directory connector) says so under its row when the sign-in is declined or fails ("Notion didn't connect because the sign-in was declined."), with **Connect** beside it. It shows **Open sign-in page** while it waits and accepts a pasted redirect address when the browser runs on another computer. **Disconnect** revokes its tokens where the server offers revocation.
- In Crew, turning on a server that no bot uses yet (an imported one, or one turned off) asks in its row which bots can use it, with the first bot ticked; **Connect** on **Brought in** asks the same. Each server's row says which bots use it ("Only for Nova", "Used by ...") and, for a command server, that it runs on this computer. A bot can add a server you named in your message (saved off), but only at a public https address: a URL on this computer, `.local`/`.internal` names, or a name that resolves to a loopback, private, shared or link-local address is refused, and you add such a server yourself. A bot's settings offer **Copy access to other bots** for an app it uses (its accounts and **Always allow** tools).
- **On this computer** lists presets for local mail (`imap-mcp`, IMAP and SMTP), calendars (`caldav-mcp`, CalDAV) and passwords (`@bitwarden/mcp-server`); each opens the form with the command filled in and empty rows for your account details. Gmail works through the IMAP preset with an app password; Google offers no hosted Gmail or Calendar MCP server that any client may use.

A connector that signs in (GitHub, Slack, a directory server, or a custom server with a sign-in) can hold several accounts: **Add account** asks for a label unique for that connector. An added account's tools carry its label in their names (`mcp__linear_work__...`, `github_...__work`), so a chat can tell them apart and a bot can use one account and not another. Signing one account out ends only that account's sessions, and **Reconnect** beside a signed-out account signs that account in again under its label. Tool calls are checked against each tool's schema before they leave the app; a long result is saved to a file in the run's folder and the model reads its start and the file's path. Images in results reach models that accept images. The app's own requests honor `HTTPS_PROXY`, `HTTP_PROXY` and `NO_PROXY`; loopback addresses always go direct.

When a server offers more than 40 tools (or very long descriptions), or the connected tools would pass the model's limit of 128, its tools are reached through three tools instead: `search_tools`, `describe_tool` and `call_tool`. Up to 20 tools that send something (messages, mail, posts) stay listed; the rest are found through search. A send through `call_tool` asks for approval exactly like a listed one, and `call_tool` waits as long as the longest call limit of the tools it reaches. This is off for a bot that chose its tools by name.


Every tool of a remote MCP connector goes through the same per-chat approval as GitHub and Slack, and the approval strip names the connector. Tools marked read-only by the server are offered as reads; exp-code still asks before the first use of each one. The approval menu also offers **Always allow in this conversation** (in Crew, **Always allow for this bot**): the choice is saved and holds until the server's address, command, arguments, or the names of its headers or variables change. Saved choices are listed under each connector in Settings, and in Crew in each bot's profile, with **Remove**.

New chats and forks automatically use the accounts connected in Settings. Adding a connector keeps existing chats’ tool lists stable for prompt caching. To add it to an existing chat, open the **…** beside its name in the sidebar and choose **Refresh connectors**. Disconnecting an account removes access immediately. If a service is unavailable, the chat continues with the other tools and retries the connection on the next turn. A line above the chat names it: a sign-in that ended offers **Reconnect** (it signs in again right there and gives the chat back its access), and one that did not answer offers **Check**, which opens its row in Settings. The bot is told for that message, so it says what is missing instead of failing. In Crew a bot's settings keep such an app in its Connectors list with **Reconnect** or **Add the key**. **Connect** on a bot's card or on the "Connect Slack" line under a reply signs in where it is and lets that bot use the app.

For example, ask exp-code to “Read issue #42, implement the fix on a new branch, and open a draft pull request.” The GitHub connector can read repository files, create branches, commit file changes, open and edit pull requests, inspect checks, and respond to reviews. You can also ask it to update an issue or merge a pull request. GitHub enforces the signed-in user's access and the repository's branch protections.

Slack starts disconnected on a fresh install. Choose **Settings → Connectors → Slack → Connect**, then select a workspace you belong to and authorize your own Slack account. The desktop verifies your account and workspace with Slack and saves the connection for your current exp-code sign-in on this computer. If you connected in 0.1.7, choose **Manage → Reconnect** once. This reuses your saved Slack client ID.

From the desktop chat, you can search and read public channels, private channels, direct messages, and group DMs that your Slack account can access and you have authorized. You can send messages to those conversations as yourself. For example, ask “Find the decision in my group DM about the release and draft a reply here.” Slack may also ask you to enable private search within Slack. Your workspace’s app policy applies. [Slack user consent for private search](https://docs.slack.dev/apis/web-api/real-time-search-api/)

Each chat asks before its first use of each tool, including reads. For example, reading a GitHub issue and opening a pull request require separate approvals. The strip above the message box names the action and highlights the tool you are approving, such as **Create pull request**. Open **Details** to inspect its identifier (`create_pull_request`), the account, and the full arguments, including the destination. You can keep typing, scroll the conversation, or switch chats while the agent waits.

- **Allow for this chat** lets the agent reuse that tool across turns with the same connection, even when its arguments change.
- To approve just the displayed call, open the arrow next to **Allow for this chat** and choose **Allow once**. The next call to that tool asks again, even if it is already waiting.
- **Deny** skips the pending calls to that tool in this chat. A later request can ask again.

Each new or forked chat asks again, including when you start a new project. Restarting exp-code also starts a fresh approval session, even when you reopen a saved chat. Switching your exp-code account clears approvals. Reconnecting a connector requires fresh approval for that connection.

The desktop host stores credentials using the operating system's secure storage and calls the providers' hosted MCP servers. Retrieved content goes to the selected model through the Experiential gateway and can appear in local conversation history. **Manage → Disconnect** removes the saved grant from this desktop sign-in. You can also revoke the grant in the provider's app settings.

### Registering a connector app

The first connection uses the provider app's **public client ID**. When a build includes one, **Connect** opens the provider's authorization page. Maintainers can set `EXP_CODE_GITHUB_CLIENT_ID` and `EXP_CODE_SLACK_CLIENT_ID` at build time. In a development build without a default ID, enter it when prompted. Teams operating their own Slack registration can override a bundled ID under **Advanced → Use a different Slack client ID**.

Official releases include the public client ID for [EXP Code by Experiential Labs](https://github.com/apps/exp-code-by-experiential-labs). Install the GitHub App on the repositories you want to use, then connect it in Settings. The release workflow accepts public IDs for either provider from GitHub Actions variables in the `desktop-release` environment or the repository.

- For **GitHub**, register a GitHub App, enable **Device Flow**, and disable webhooks. Under **Repository permissions**, set **Contents**, **Issues**, and **Pull requests** to **Read and write**. Set **Checks** and **Commit statuses** to **Read-only** so the agent can inspect CI results. To distribute the app, choose **Any account**. Each installation can select its own repositories. If you update an existing registration, the installation owner must accept the additional permissions. Enter the app's Client ID in exp-code. [GitHub App device flow](https://docs.github.com/en/apps/creating-github-apps/authenticating-with-a-github-app/generating-a-user-access-token-for-a-github-app#using-the-device-flow-to-generate-a-user-access-token) · [Changing GitHub App permissions](https://docs.github.com/en/apps/maintaining-github-apps/modifying-a-github-app-registration#changing-the-permissions-of-a-github-app)
- For **Slack**, the person maintaining the integration registers the OAuth client. Use the [exp-code Slack app manifest](../../agent/desktop/slack-app-manifest.json) in Slack’s **App Manifest** settings. It enables PKCE, registers the desktop callback, and requests user permissions for public conversation access and sending. The individual can grant optional private-channel, DM, and group-DM permissions. Copy the public **Client ID** from **Basic Information → App Credentials**. Using the same registration across independent workspaces requires Slack Marketplace approval. Each person selects their own workspace and authorizes their own account. [Slack’s desktop agent guide](https://docs.slack.dev/ai/slack-mcp-server/connect-to-harnesses/) · [Slack desktop PKCE](https://docs.slack.dev/authentication/using-pkce/)

## Local execution and storage

- The Electron main process launches the bundled headless exp-code runner as a child process.
  A packaged app includes its Node runtime; users do not need a separate Node or exp-code install.
- The selected folder is the runner's working directory. Local tools such as `read`, `write`,
  and `bash` each require first-use approval, including in chats with no connectors enabled.
  For `bash`, **Allow once** runs the displayed command. **Allow for this chat** also permits
  subsequent shell commands in that chat. Commands run with your user permissions and can
  access files outside the selected folder and use the network.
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
  open in a browser. The optional browser tool asks for approval through the desktop app.

## Run from a checkout

Install Node.js 22.19 or newer and npm 11 or newer. From the repository root:

```sh
npm --prefix agent ci
npm --prefix agent/desktop ci
node agent/desktop/node_modules/electron/install.js
npm --prefix agent/desktop run dev
```

Add `EXP_CODE_DESKTOP_VARIANT=crew` before the last command to open Crew.

### Run the Crew preview from source

The Crew preview builds and runs on macOS (Apple Silicon or Intel) or Linux from a checkout; there is
no installer for it. You need git, Node.js 22.19 or newer and npm 11 or newer (`node -v`, `npm -v`;
`npm install -g npm@11` updates npm). On macOS, the Xcode command line tools (`xcode-select --install`)
provide git and the compiler for Crew's computer-use helper; without it the app still runs, minus that
helper. From a folder of your choice:

```sh
git clone https://github.com/experientiallabs/experiential.git
cd experiential
git checkout exp-desktop-crew-preview
npm --prefix agent ci
npm --prefix agent/desktop ci
node agent/desktop/node_modules/electron/install.js
npm --prefix agent/desktop run dev:crew
```

`dev:crew` builds the CLI and the app, then opens Exp Desktop Crew. Later, `npm --prefix agent/desktop
run start:crew` opens it again without rebuilding. Quitting the app (Cmd+Q, or closing the terminal
command with Ctrl+C) stops it.

- **Sign in.** Choose **Sign in with Experiential**: your browser opens, you approve access with your
  Experiential account, and the app is signed in. Models, credits and connectors are your account's.
- **Data.** The preview keeps its conversations, bots, settings and saved sign-in in its own folder,
  `~/Library/Application Support/Exp Desktop Crew Preview` on macOS and
  `~/.config/Exp Desktop Crew Preview` on Linux (`EXP_CODE_DESKTOP_DATA` chooses another), so it never
  shares data with an installed Exp Desktop and both can run at once.
- **Update.** From the checkout: `git pull`, then `npm --prefix agent ci`, `npm --prefix agent/desktop ci`
  and `npm --prefix agent/desktop run dev:crew` again.
- **Remove.** Quit the app, delete the checkout folder and the data folder above. On macOS the saved
  sign-in is encrypted with a key Electron keeps in the login keychain as "EXP Code Safe Storage" (shared
  with an installed Exp Desktop; leave it if you use one).

## Build an application

```sh
npm --prefix agent/desktop run package
```

Build natively on Apple Silicon macOS or Linux x64. The unpacked application is written to
`agent/desktop/out/mac-arm64/Exp Desktop.app` or `agent/desktop/out/linux-unpacked/`.
Only the built app, runner, and license notices are staged. No source checkout, environment
files, credentials, or development dependencies are packaged. This command makes an unsigned
preview without consulting signing identities in the developer's Keychain.

To make installers and SHA-256 checksums:

```sh
npm --prefix agent/desktop run make
npm --prefix agent/desktop run test:installers
```

The output directory is replaced on each package build. macOS produces
`exp-code-<version>-macos-arm64.dmg` and `.zip`; Linux produces
`exp-code-<version>-linux-x64.AppImage` and `.deb`. Each has an adjacent `.sha256` file.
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
   `package.json` and `package-lock.json` and that version's notes in
   `agent/desktop/release-notes/<version>.md` (shown under **What's new** in the draft), and
   confirm main's CI passes.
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
Shared controls (buttons, dialogs, menus, tabs, toasts, form controls, avatars, model names, credits,
approval cards, the media viewer) and the design tokens they use live in `agent/desktop/src/renderer/ui/`
and `style.css`; `ui/UI.md` lists each one. `EXP_UI_GALLERY=1 npm --prefix agent/desktop run test:e2e -- ui-gallery`
renders them all headless in light, dark and at 780px for review.

## Verification

```sh
npm --prefix agent/desktop run build
npm --prefix agent/desktop run typecheck
npm --prefix agent/desktop test
npm --prefix agent/desktop run test:e2e
```

Every Playwright run is headless: `EXP_CODE_DESKTOP_HEADLESS=1` (set by `playwright.config.ts` and
in every spec's launch environment; use it in screenshot scripts too) creates windows off screen and
never shows or focuses them, hides the Dock icon and keeps the app from becoming active on macOS, and
sends nothing outside the app (no system notifications, tray item, global shortcut, login item,
browser or Finder window, or permission prompt; `src/main/desktop-headless.ts`). Page screenshots
still paint. Specs run one at a time. Linux GUI tests need a display, for example
`xvfb-run --auto-servernum npm --prefix agent/desktop run test:e2e`. CI exercises both development and packaged apps on macOS and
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
