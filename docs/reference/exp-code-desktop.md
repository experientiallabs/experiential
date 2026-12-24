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
its own **Current** row, with the model an alias serves now, and the highlight starts on it.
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
  catalog's recommended one). The chat is the same turn view as a local chat, without a terminal:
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
  bot whose agent was deleted elsewhere offers to become a local bot again. Removing the bot deletes
  its cloud agent once the removal is final (after the undo window).
- **Cloud bots never run on this computer.** A message that reaches one another way (an automation,
  the Bot API, a thread) is sent to its cloud machine. Other bots ask it with the `cloud_bot_ask`
  tool, which runs its turn in the cloud and returns its answer; it is never a local teammate. A
  cloud bot cannot be in a channel yet (a channel's rounds run here): adding one is refused with a
  one-line reason, and Move to cloud asks first to take the bot out of its channels.
- Create actions show only when the key may create (`canCreate`); the list always shows. With a
  price per container minute, the create dialog, Keep on and the schedule say "about N credits a
  minute while running", and "sleeps after N minutes idle" from `idleStopSeconds`.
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

Crew is a second view of the same app: a roster of bots in a chat app. Start it with
`EXP_CODE_DESKTOP_VARIANT=crew` (unset or `classic` opens the usual app). Crew keeps its own profile,
`EXP Code Crew` next to the usual one, so both can run at once; `EXP_CODE_DESKTOP_DATA` still chooses
another folder. Sign-in, credentials, connectors, skills, tool approvals and the runner are the app's own.

- **Bots.** Each bot is a named exp-code agent with a role, a personality (standing instructions it reads
  before every message), a model from your catalog, a color, and its own conversation and temporary
  folder. Message a bot like a contact. Its side panel has **Activity** (what it is doing, its waiting
  messages), **Threads** (all its conversations), **Library** (files it wrote, its skills, and the
  connected accounts it may use) and **About**. **Threads**: a bot can hold many conversations; start
  one from the bot's menu, the **+** menu or Cmd/Ctrl+Shift+N (new threads work in the bot's working
  folder), rename, archive, delete or make one the bot's main conversation.
- **Sidebar.** Search filters bots, channels and threads. The **+** menu creates a bot, a thread, a
  channel, a bot from the ready-made gallery, or opens archived bots. Pinned bots also show as tiles at
  the top; drag rows to reorder (Alt+Up/Down with the keyboard). Each row shows what the bot is doing
  (its current step, waiting for approval, queued, paused, failed), when it last changed, and an
  unread dot. Right-click a bot (or use its **...** button) to pin, mark unread, start a thread, rename,
  edit, duplicate, copy its conversation ID, pause or stop it, pause every bot, hide, archive or delete
  it. Deleting can be undone for six seconds; archived bots start no work and come back from
  **Archived bots**.
- **Bot settings.** The gear in a bot's panel opens its settings, saved as you edit: name, role, color
  and picture (a color and initial, or an uploaded picture you frame); standing instructions and reply
  style; model, reasoning effort and up to three backup models (used in order when the model is
  overloaded, down or rate limited); whether tools ask before their first use in each conversation or
  run without asking; the working folder for new threads; how many of its threads run at once; and
  rules every bot reads.
- **Command palette, search and shortcuts.** Cmd/Ctrl+K finds bots, channels, conversations, commands
  and message text; the sidebar's search lists matching messages under the list; Cmd/Ctrl+F finds text in
  the open conversation. Search reads a local index of every conversation, kept current as runs end.
  Cmd/Ctrl+/ (or ?) lists every keyboard shortcut; Settings > Help shows the same list, and the app
  menu's items use the same keys.
- **Home and inbox.** Home shows what needs you, what is working and recent conversations. The inbox
  (the sidebar's Inbox row, or Cmd/Ctrl+Shift+I) collects bots' questions, tool approvals, messages bots
  wrote to you and turns that failed; answer a question or approve a tool there, and it goes to that
  chat. Below them, **Notifications** lists replies in other chats, spend caps and what features report,
  by day; a row opens its chat. The Inbox row counts what waits and what is unread.
- **Places.** The rail at the window's left lists the places your bots work on this computer: Private
  (each bot's own folder) and project folders you add. Choose one to list its bots, or show every place's
  bots together, grouped. A conversation keeps its folder; the composer's place button starts a thread
  in another place.
- **Thread folders.** A bot's threads can be filed in folders, snoozed (until new activity, 6 PM or
  9 AM tomorrow), and selected in bulk in the Threads tab to archive, delete or name by their content.
  A thread can be pinned (it leads the bot's list with a pin mark) or marked done (it leaves the open
  list, folded under **Show done** in the Threads tab, until something new happens in it). The chat
  pill's menu lists the bot's threads with **New thread**, and on a thread **Pin thread**, **Mark done**,
  **Archive** and **About**; a thread's title carries **Back to main**; `/archive` and `/delete` act on
  the open thread (delete asks first).
- **Follow-ups and channels.** A message sent while a chat works goes into the running turn (Enter), or
  waits for it to end, or restarts it. In a channel, "@name stop" stops that member (it sits messages out
  and later reads what it missed); "@name" or "resume" brings it back, and Stop {name} stops one member
  while the channel works. Turns stop when they make no progress: a channel turn after five minutes (or
  the conversation's own limit), any silent turn after twenty (Settings > Crew turns).
- **Chief of Staff.** One bot can coordinate the others from its own chat (**Make Chief of Staff** in its
  menu): it hands work to every other bot that is not paused or archived. With departments, it
  coordinates across them through each department's chief, who gives the work out inside the
  department; bots in no department take work from it directly.
- **Standing instructions, checks and cache.** A bot's standing instructions are mirrored to its SOUL.md
  (Show file in its settings); an outside edit waits for you to use the file or keep the saved version,
  and the last five changes can be undone. Check before done has another model or bot check each
  finished answer: up to three checks and two fixes. Idle chats with a big context can keep the model's
  prompt cache warm with a small hidden request every fifty minutes.
- **Bot tools.** Bots can rename their thread, set their main thread, list threads and models, split a
  job into parallel threads (swarm) and write to your inbox.
- **Channels.** A channel is a group chat with a lead bot and up to seven members, shared instructions
  every member reads, and its own folder: a project folder you choose when you create it, or a private
  one. **Who responds** (the header select or the channel's **Room** tab) decides who answers a message
  that mentions no one: the lead, who hands work to the others with the subagent tool; everyone, in
  turn; only who you @mention (a plain message wakes nobody); or **Pick automatically**, where a small
  gateway model (Settings → Channels; `experiential-small` by default) picks the best-fit member within
  1.5 seconds and the lead answers when it is less than 60% sure. The member you last named alone keeps
  answering in that mode. Type @ for a menu of members, departments and @everyone; mentions inside code
  and quotes do not count, and a name two targets share is refused.
- **Rounds.** Members answer one at a time, never in parallel within a channel. **Turns per member**
  (1 to 5) repeats the round; on its last turn a member is told to wrap up. Each turn reads the channel's
  last 30 lines with who said them. A reply that @mentions a member wakes it next, up to six hops; an
  @everyone in a reply wakes only members who have not spoken in that round; a reply of exactly (pass)
  counts as none. A message sent while the channel works waits in the queue under the transcript
  (messages within two minutes join into one) and runs when the round ends. "@Name stop" holds a member
  until "@Name resume" (or Hold in the Room tab). A turn past the **turn time limit** is stopped.
- **Finish together.** Start a message with `/goal` (or the **Finish together** toggle above the box):
  the first member it mentions, else the lead, coordinates and hands one step at a time to a member,
  ending each turn with a hidden decision, until the goal is completed, needs you, or is blocked. A run
  stops at 13 turns, after three turns without a decision, or when the same step is assigned three times.
  Bots in a channel also get `list_rooms`, `list_room_targets`, `post_to_room` (post into another channel
  they belong to, with limits against floods and loops) and `room_plan` (shared plan pages).
- **Threads.** A channel holds threads, each its own conversation; the channel's own is its main
  thread. Switch threads from the header, or open **Threads** to see the channel as a feed where each
  line you write starts a thread. A thread can be renamed (new threads are named by the routing model
  after their first message), pinned, closed and reopened (your next message reopens it), archived,
  forked or deleted, and keeps its own turn time limit. A member whose context in a thread passes 120k
  tokens is flagged once, with an action to continue in a fresh thread that starts from the recent
  messages. A member that worked but ended without a reply is asked once for a short result. A member
  busy elsewhere is waited for up to 30 minutes, and a paused department's bots sit rounds out.
- **Team tools.** Every bot can list the crew (`list_bots`) and models (`list_models`), propose a new
  profile or model (applied when you allow the tool request), and talk to another bot
  (`talk_to_bot`), which opens a channel of the two that you can read and reply into. In a channel,
  bots can start, list, rename and post to threads, close the thread when done, and hand work to
  members (`coordinate_bots`, then `coordination_status`); a lead can also retry a failed thread, create
  bots and create or change the channels it leads.
- **Departments and the team map.** A department groups bots (each bot in at most one) with a color, a
  department chief (**Make department chief** in the bot's menu), shared instructions every member reads,
  and defaults for new bots. Manage them from the
  sidebar's **Departments** section and the bot menu. The team map (the map button in that section)
  shows departments as tiles you drag and zoom; drag a bot to another department to move it, and use the
  composer at the bottom to message tagged bots, each in its own chat.
- **Departments in skills and files.** The Skill Finder's sidebar lists each department with how many
  library skills it grants; open one to see its bots. Drop a skill on a department to grant it (a bot's
  own skill moves into the library first), or drop a bot on it to move the bot there (on the
  **Departments** heading, out of every department); a closed department opens when a drag rests on it.
  A library skill's **Departments** picker in the Finder's preview does the same. A granted skill is
  scoped to its departments: their bots get it (granting puts it back on their lists), no other bot or
  channel does, and a bot's own choice still wins: taken off its list or turned off, it stays out. The
  Finder's **Show: All folders** lists every place (Library, Built-in, departments, bots, found folders)
  with its count; Enter opens one. A bot's **Skills** settings list its own, library and built-in
  skills once, each with **Run**. A chat's menu (**More** › **Memory**) opens that conversation's notes
  (a channel's team memory), and a bot's **Activity** says what it remembers. Grants live in `crew/skills/department-skills.json`;
  an unreadable file grants nothing. **Share learned skills with the department** (Settings, Skill
  learning: Off, Ask or Automatic) moves a bot's learned skill into the library for its department when
  you enable it; teammates whose conversations are under way keep their skill list (and prompt cache)
  and are told about the skill once instead. The Files page's **Files scope** shows all team files or
  one department's folder, `departments/<name>` in the team files.
- **Working at the same time.** Bots and channels run concurrently, one run per chat, up to six at once
  (`EXP_CODE_DESKTOP_MAX_RUNS`, 1 to 32). A message past the limit waits in a queue and starts when
  a run ends; **Stop** withdraws it. The sidebar shows which chats are working, queued, waiting for a
  tool approval, or have a reply you have not read. The approval strip shows the open chat's request;
  a link above the message box opens the next chat that waits.
- **The chat.** While a bot works, **Enter** sends your message into the running turn (steering) and
  **Tab**, **Alt+Enter** or **⌘/Ctrl+Enter** queue it for after the turn; the arrow beside Send also offers **Restart turn**.
  Queued messages can be edited, deleted or sent into the turn; **Stop** keeps them until you send the
  next one. Hover a message (or right-click it) to reply, copy, react, pin, see the Markdown source,
  download it, edit your message (a new version with 1/2 arrows), regenerate the reply, or fork the
  conversation from it. Edits, versions and fresh starts move the point the model continues from in
  the conversation's transcript, so the model sees only the version on screen. **⌘F** finds text in
  the chat (other versions are listed under it). The bot's menu in the header copies or downloads the
  chat as Markdown, starts fresh, compacts older messages into a summary, shows the credits it used,
  and opens an inspector of the raw run events. Type **/** at the start of a message for commands
  (`/goal`, `/fork`, `/btw` for a side question kept out of the chat, `/new`, `/compact`, `/context`,
  `/setup`, `/refine`, `/swarm`) and the bot's skills; **@** mentions a channel's members. Attach
  files with **+**, drop or paste them; a paste of 900 characters or 12 lines becomes an attached file.
  Replies render tables (search, sort, CSV), highlighted code, math, links with a preview card on hover,
  and remote images only after **Load image**. Bots can ask for a key (saved privately in the chat's
  folder), a sign-in, or a connector through cards in the chat. Settings → Chat chooses the send key,
  suggested replies (off by default; one small model call per reply) and whether each turn's steps show.
  The chip under the message box sets how much a bot may do before it asks (**Ask for approval**,
  **Auto-accept edits**, **Full access**, plus commands that run without asking), per chat. A bot's plain read or listing (`read`, `ls`, `find`,
  `grep`) inside its own chat folder never asks; `grep` is offered where ripgrep is installed, and nothing
  is downloaded. `write` onto a broken link refuses and names it until the bot asks to replace the link. No level,
  allowlist or saved grant covers a sensitive call: a connector write that sends or posts (a Slack message,
  a GitHub pull request or merge, a tool a remote MCP server does not mark read-only), a feature tool
  that can send data out (`secrets_run`), or a `write`/`edit` outside the chat's folder (links followed).
  Each one asks, with **Allow once** or **Deny** only. So does a command under the safety floor (one that
  could erase a home folder or a disk, or stop the computer), at every level, Full access included: the
  reader goes through launch wrappers (`env`, `nice`, `timeout`, `stdbuf`, `setsid`, ...), `sh -c`,
  `$(...)` and backticks, and PowerShell's encoded commands (`main/command-floor.ts`). A bot at Full
  access is told to wait for a yes before booking, buying, paying, sending, signing up or cancelling.
  A bot's **Tools** tab can let it send on your behalf without asking (connector writes that go out);
  every other bot still asks. Other cards also offer **Allow for this request** (the same tool for the
  rest of that turn, never for a sending call) and **Cancel turn**. Card arguments are scrubbed of
  credential-shaped text, and an answered, expired or cancelled card leaves one settled line in its
  turn (kept in the run's `approvals.jsonl`); an answered question says what was chosen.
  A network MCP server's own read-only claim is shown
  as a hint, never trusted: mark the server **Treat as read-only** in Settings to stop the asking. A `wait_until`
  on a URL is outbound too, and `post_to_room` asks once per chat; every tool that runs without asking is
  listed with its reason in `crew-features/tool-approval-audit.test.ts`. Grants carry each tool's digest,
  so a tool whose description or schema changes asks again, and Settings shows how a server's tools
  changed. Editing a server so it runs, reaches or receives something new keeps it off, without starting
  it, with the difference listed; a plugin of a name already added opens as an update with its changes.
  Results from connectors, MCP servers and `web_fetch` reach the model fenced as untrusted data (screens
  and the terminal show the plain result). `request_secret` keeps the value in the encrypted secrets vault
  for the asking bot, used only through `secrets_run`; vault values are hidden from its output in common
  encodings, and credential-shaped text is removed from that output, run event logs and diagnostics. A page
  in the chat opens a link only after you confirm it. Settings, **Commands**, **Keep commands in the
  chat's folder** (off by default) runs every shell command under macOS `sandbox-exec`, allowed to write
  only in the chat's folder and temporary folders; where it cannot run, commands are refused. A finished
  turn that changed files offers **Put files back** (the files it wrote or edited are restored from
  copies taken before each change; commands cannot be undone) and **Redo this step**. Bots can ask
  several questions at once, update their own role or instructions (with Undo), and teammates can
  ask their lead a question the lead answers when it delegates again. Mermaid diagrams render from a
  separately loaded part of the app; HTML pages preview in a frame that runs no script and loads
  nothing. Links like `exp-code://settings/connectors` open Settings.
  The chat's state beside its runs (versions, pins, reactions, queue, file copies, waiting cards) is
  kept in `crew/chat/`; approval levels in `tool-approvals.json`.
- **Review security reports.** The message box's **+** menu has **Review security reports…**: pick one
  JSON file with complete base and head diagnostic reports for a change (SARIF 2.1.0 pairs, or the
  normalized format) and the changed line ranges. The main process reads it (8 MiB, no links followed,
  duplicate fields refused), compares it on this computer and shows the result beside the chat: new
  high-confidence findings on changed lines, findings that may be new (a content fingerprint cannot tell
  a move from a copy), or no confirmed new findings within the stated scope (the checks, changed lines
  and revisions compared), plus what is not checked. Invalid or incomplete reports say coverage is
  missing. Nothing is sent, fetched or run, and report text, links and HTML are never shown. The same
  comparison is `exp-code review-reports <file>`.
- **Automations.** Bots act without a new message from you. A bot sets one up when you ask for
  recurring, timed or event-driven work ("every weekday at 9, summarize my inbox", "remind me in two
  minutes"), or you create one on the **Automations** page (sidebar). Three kinds: a **schedule** (once,
  every N minutes, daily, weekdays, chosen weekdays, monthly, yearly or a five-field cron, in a time
  zone); a **webhook** (`POST http://127.0.0.1:<port>/hooks/<token>` with `Authorization: Bearer
  <secret>` or a GitHub `X-Hub-Signature-256`; the listener binds to loopback only, refuses browser
  calls, and logs every call with its outcome; reach it from outside only through a tunnel you run);
  and an **app event** (a read-only tool of a connected connector, checked at most every 15 minutes:
  a changed answer starts a run, because no connector in the directory pushes events). Each run is an
  ordinary turn in the bot's or channel's chat, marked with a run card. A run that is due while the
  bot works is skipped or queued (the overlap setting); when the app was closed or asleep, the newest
  missed occurrence within 12 hours runs late on the next start or wake and older ones are logged as
  missed. Runs nobody watches stop after the automation's time limit (at most 4 hours), 400 model
  requests, or 5 declined tools. A run that cannot start because you must sign in, add credits or
  reconnect waits, marked **Needs you**, and starts once the cause clears. Bots can also **check back**
  once at a chosen time, or **wait until** a URL answers, a file exists, a process ends or a teammate
  finishes (no model call while waiting; 10 open waits per bot, 50 in all, 1 minute to 168 hours).
  A **goal** ("work until done", started from the message box or set on an automation) keeps one chat
  working turn after turn until the bot calls `goal_done`, you stop it, or its turn, credit or time
  budget runs out (defaults 20 turns, 200 credits, 120 minutes). An automation can run a **program**
  first (a JavaScript function body with the `shell` and `fetch` tools it declares, run locally in a
  worker in the bot's folder): it decides whether the model runs and what it is told; a program a bot
  wrote runs only after you approve its exact source. Routines can carry attached files (copied into
  `automation-files/` before each run). A failed run is retried after 2, 10 and 30 minutes; a run
  with no news for 15 minutes is stopped and retried; runs cut off when the app closed are retried
  on the next start. App events that arrive while one waits join its run. **Idle reclaim** finds
  rebuildable folders (npm packages, Python environments, build caches) in private bot folders
  unused for 7 days; it reports them by default and deletes them only when set to automatic, and the
  bot is told on its next run. Project folders are never touched. The page's **Health** report lists
  what needs attention.
  The bot tools are `trigger`, `trigger_info`, `delete_trigger` (with undo from the chat card),
  `check_back`, `wait_until`, `list_waits`, `cancel_wait`, `goal_progress` and `goal_done`. Runs started by a webhook or app event
  cannot change automations. Data lives in `crew/automations/` (webhook secrets encrypted with the OS
  key store when available). The page can keep the computer awake while automations are due and
  shows system notifications when unattended runs finish or need you.
- **Voice.** Voice runs on the gateway's Deepgram models: speech through `/v1/audio/speech` (the Aura
  model, 92 voices in seven languages) and listening through `/v1/audio/transcriptions` (Nova-3). The
  models come from `GET /v1/models`; Settings > Voice can pick others the key lists. Every reply has a
  speaker button (read, pause, resume, stop; Markdown is read as prose, code and tables are named, keys
  and tokens are masked). A bot's **Voice** tab picks its voice (searchable, with samples), reads its
  replies aloud while they stream (block by block), allows voice notes (the `send_voice_note` tool: a spoken note under the
  reply with its words as the transcript), a voice note with every reply, playback speed and desktop
  notifications. **Start dictation** in the message box's + menu dictates into it (**Cmd+D**, Esc
  stops; not offered while signed out). Settings > Voice and media picks the microphone (System default,
  or one of this computer's; an unplugged choice records from the default with a notice). The phone in
  the header, or **Call <bot>** in the + menu, starts a take-turns call: you talk, a pause ends your turn (Settings
  > Voice > Wait after you stop talking), the words are sent as your message, and the reply is spoken
  in the bot's voice. While a bot works it says what it is doing; a tool approval is read out and
  answered with a spoken yes or no (skills are approved in the chat); Space interrupts, Esc or "hang
  up" ends the call, Control+Option held is push to talk, and leaving the chat hangs up. The strip says
  where your voice goes until something is said; replies to messages you type are read too (Settings:
  Read replies to typed messages), and a call hangs up by itself after minutes of silence (default 5).
  Saying a question card's option answers with it; a login, key or connection request is filled on its
  card, never by voice; a voice note stays paused during a call. A call leaves one row under its last
  reply (or, when it ended by itself before anything was said, at its time) that opens its record (your
  requests, the approvals decided by voice, why it ended). Channel calls start with a spoken prompt
  naming the members, speak each answer in the answering member's voice, direct a turn that starts with
  a member's name to them and one that starts with "everyone" to all. Live talk-over calls need a
  streaming speech lane the gateway does not serve yet. **Talk from any app** (needs the key helper):
  hold Control+Shift anywhere to talk to the open chat; a small panel at the bottom of the screen shows
  what was heard and the answer, and clicking it opens the chat (on a call the keys talk on the call). Recording asks macOS for the microphone the
  first time (the app window may record audio only); a clip is sent to the gateway, never kept.
- **Images and video.** A bot's `generate_image`, `edit_image`, `generate_video`, `speak` and
  `transcribe` calls show as cards in the chat: making (a clip shows progress and time), done, failed
  or unfinished. A picture opens a full view (arrow keys step through the chat's pictures and clips,
  scroll or double-click zooms, drag pans), and cards and the viewer copy, download, show in folder,
  or put a picture on the next message to edit it. Settings > Images and video picks the image and
  video models (bots and avatars use them; a bot's Voice tab can override them; video models show their
  price a second) and how many per reply, which the tools enforce. `speak` is offered only while the
  bot's voice notes are on, and says how long its clip runs. Paste, drop or attach pictures to a message: they are saved in the chat's `attachments/`
  folder and named to the bot (10 per message, 10 MB each). Clips (MP4 or WebM, 100 MB) play on
  request from their chip, and four stills sampled from each go with it, since models read pictures.
  When the bot's own model cannot see pictures, the message goes to one that can (Settings > Images
  and video > Messages with pictures) and the reply says so. Bots can set a picture's detail, pass up
  to four reference pictures, make a looping GIF, save working files where they choose (shown small
  in a row under the reply), quote a clip's price before making it, and show a file or a small
  interactive widget (sandboxed: no app, file or network access). Each clip's cost (the gateway's
  charge, else the catalog's published per-second price) counts against a daily clip limit in credits;
  the first clip carries a one-time note about it. Images and clips are refused in runs a person did
  not start (triggers, schedules). The settings' Test buttons make a real short call: voice speaks a
  line and hears it back, images make one small picture, clips ask the clips service without making
  one. A bot's Voice tab also generates its picture from a description through the image model, or
  takes an uploaded one, cropped and drawn as a circle, a rounded square or a square. The sidebar shows
  a call in progress.
- **Storage.** Bots and channels are kept in `crew/roster.json` (versioned and migrated on start) in the
  app's data folder; their conversations are ordinary conversations of the app, with the bot's or
  channel's name as the title. Rosters saved with teams open as channels. Channel rounds keep their
  log in `crew/rooms/`, and departments in `crew/departments/departments.json`.
- **Notifications.** A bot that finishes, needs an approval or an answer, or fails raises a system
  banner unless its chat is open in the focused window; one banner per bot, a newer one replaces the
  older, and a click opens that chat. **Settings → Notifications** turns each kind on or off, sets each
  bot's or channel's rule (everything, only when it needs you, or off) and keeps a feed of recent
  notices. The dock badge counts chats with an unread reply. Other Crew features notify through
  `notifyCrew` in `main/crew-features/shell/index.ts`.
- **Spending, caps and pausing.** Crew counts the credits each run used (the gateway's charge on every
  model response; 1 credit = 1 cent) per bot, shown in **Settings → Spending** and a bot's **Usage**
  tab, with a CSV export. Work a lead hands to a teammate is charged to the teammate (the runner reports
  each delegated task's cost by agent on the `subagent` tool's end event). A cap in credits per day, per
  month or in total, for one bot, for a channel (every member's work in it, set in the channel's **Usage**
  tab) or for every bot together, is checked before new work starts (a run that crosses it finishes); a
  lead is told not to hand work to a paused or capped teammate. A bot at its cap, or
  paused from its menu (**Pause bot**, **Pause every bot**, or the menu bar item), keeps new messages,
  triggers included, under the message box until it is resumed or the cap is raised (a message sent with a
  skill keeps it); pausing also stops what it is doing. Bots read their own usage with the `usage_read` tool.
- **Approvals.** A bot's **Usage** tab sets how it asks before using tools: ask (each tool once per chat),
  edit files without asking, or use every local tool without asking; tools of connected accounts always
  ask. Its command allowlist lets exact shell commands run without asking. A lead's level covers the
  teammates it hands work to, since their work runs inside its run.
- **Password managers.** A secret can come from 1Password (`op://vault/item/field`) or Bitwarden (an
  item and field) through their own command-line tools, `op` and `bw`, found only in fixed folders and
  used only when they answer `--version`. The value is read when a bot's command needs it and is never
  saved; Bitwarden is unlocked from Settings for 30 minutes at a time and the session stays in memory.
- **Updates.** **Settings → Updates** checks the app's GitHub releases (`exp-code-desktop-v*` tags of
  experientiallabs/experiential) and nothing else, downloads the installer for this computer, checks it
  against the release's `.sha256` file (a mismatch deletes it), then installs: an AppImage is replaced
  and restarted, a `.deb` opens in the system installer, a `.dmg` opens for you to drag the app. It can
  check automatically and install an AppImage when the computer is idle and no bot works. What's new
  shows the release notes once after an update.
- **Activity.** **Settings → Insights** shows credits per day, by bot and by model over 30 days; a run in
  Spending opens its trace, a timeline of model responses, tools and each teammate's work. A credit or
  plan limit shows as a card in the chat; the header shows the chat's credits and the message box a ring
  for the day's plan usage. A notice appears when the disk holding Crew's data is nearly full.
- **Inbox, tips and shortcuts.** Recent notifications are in the Inbox (Cmd/Ctrl+Shift+I); a chat opened
  with replies you have not seen shows a **New** line above the first. There is no tour: a one-line tip
  shows once beside what it is about, when it helps (Settings → Help shows the tips again and lists the
  shortcuts; so does Cmd/Ctrl+/). The Crew menu has New
  bot (Cmd/Ctrl+N), New channel (Cmd/Ctrl+Alt+N), Go to bot 1 to 9 (Cmd/Ctrl+1 to 9), previous and next
  chat (Cmd/Ctrl+Shift+[ and ]) and the Inbox; the View menu has the sidebar (Cmd/Ctrl+\), Find in
  conversation (Cmd/Ctrl+F) and Keyboard shortcuts; a global shortcut (Control+Option+C, or Ctrl+Alt+C on Linux) brings Crew forward.
- **Appearance.** **Settings → Appearance** has color themes, an imported theme file (color tokens only,
  checked strictly), the bot's color for your messages, showing tool steps, chat width, interface font,
  text size and spell checking. The window reopens where it was; right-click offers spelling fixes.
- **Settings search and Advanced mode.** The search box above the sections finds sections and the rows in
  them and scrolls to the row. Turning **Advanced mode** off (per computer) hides technical sections such as
  Diagnostics; search still finds them, marked Advanced.
- **Secrets.** **Settings → Secrets** keeps keys and tokens in the system keychain (Electron
  safeStorage), with a `.env` import and a choice of which bots may use each. Values never reach the
  window or a model: a bot lists the names with `secrets_list` and runs a command with some of them in
  its environment through `secrets_run` (asks once per chat), whose output shows `[NAME]` in place of
  any value.
- **Startup and power.** **Settings → Startup and power**: open at login (installed builds; starts
  hidden in the menu bar), the menu bar item (who works, who waits, pause every bot), keep running when
  the window closes, and keep the computer awake while bots work (not on battery unless allowed).
  `--hidden` starts Crew without its window; a second `--hidden` launch leaves it hidden.
- **Links.** `exp-crew://bot/<id>`, `exp-crew://channel/<id>`, `exp-crew://thread/<conversation>?owner=<id>`
  and `exp-crew://settings/<section>` bring the window forward and open that chat or page. They never
  send, stop or create anything; a link that arrives while Crew starts opens once its bots are loaded.
  **Copy link** is in every bot's and channel's menu. Installed builds register the scheme.
- **Language.** **Settings → Language** follows the system or picks one of 19 languages; Persian turns
  the window right to left. Crew's text lives in `renderer/crew/locales/`, English first; a unit test
  fails on hard-coded English under `renderer/crew/` and on a pack missing a key or a placeholder.
- **First run and diagnostics.** On an empty profile Crew asks your name and sets notifications on one
  screen, then makes a first bot (named already) or the ready crew; an import with bots skips that, and
  its Done screen offers the other tools found here (`EXP_CODE_DESKTOP_ONBOARDING=off` skips it all).
- **Progressive exposure.** A new profile starts with the basics: talk to a bot, approve, see what
  changed. Each surface appears the first time it can mean something, from facts in your own data: the
  right panel opens on Files after a bot's first real work; the call button, New automation and Work
  until done after a first reply; New channel at two bots; departments at five; a Workspace page once
  you reach it or once something is in it (the hub's **Show all** lists the rest). Home suggests one next
  step at a time. Under the latest reply, one line points at what just became possible: "Make it an
  automation" for a repeating request (read in every language Crew ships), "Ada will remember this"
  after a first save to memory, "Connect Slack" when the talk names a connector. Cmd/Ctrl+K reaches every
  page and keeps it from then on, and **Settings → General → Show all features** shows everything at
  once. Expert controls need Advanced mode: security reports, the command allowlist, the inspector,
  compact context, the voice and speech models and the turn pause, the memory upkeep model, the native
  helper, and scripts, the command line and their keys. The Inbox row counts only what needs you and is
  not on screen (an approval in the open chat is answered there), the same set Home's line reads. The state is one local file per profile
  (`discovery.json`, `main/crew-features/discovery.ts`); profiles from before keep every surface.
  `EXP_CODE_DESKTOP_ONBOARDING=off` shows everything with no tips; `EXP_CODE_DESKTOP_DISCOVERY=on`
  keeps the staged model on such an install (tests) and `=all` shows everything. **Settings → Diagnostics** copies or saves a bug-report
  file (versions, settings, recent runs and the log; no messages, files, names or secrets) and opens
  Crew's data folder. **Settings → Help → Health check** lists what the health scan found in the
  last half hour of bot work (`main/crew/health-scan.ts`: the same failing call three times in a run,
  a failure repeated across runs of one chat, runs that stopped early, costly runs; tool names and
  counts only, never text), each with Open chat; `exp-code crew health [--json]` prints the same list.
  **Health details** (Advanced, beside Diagnostics) holds the decisions log (routing with the routing
  model's certainty, pauses, caps, approvals; ids and numbers only, the newest 2000, per-bot filter and
  CSV export), the start time and each process (runners named by their bot), and per-bot caches with
  Clear (refused while that bot works). A failed start writes `<data>/logs/startup.log` and offers Try
  again, Open logs and Quit; a bot's process that dies mid-turn ends the turn as "Stopped unexpectedly"
  with Retry. Bot pictures live as files in `crew/avatars/` (the roster keeps their names).
  `EXP_CODE_DESKTOP_NOTIFICATIONS=record` keeps banners in the app for tests.
- **Sharing and templates.** A bot, a channel or the whole team travels as one *Crew file*: Markdown
  with YAML frontmatter (`format: exp-crew`, `version: 1`, `kind: bot | channel | team`) holding names,
  roles, personalities, colors, models, skills, the connector ids each bot uses, and channel structure
  (lead, members, who answers, instructions). Ids, conversations, memory, files, pictures, project
  folders, feature data, accounts and keys are never written, and credential-shaped text is replaced
  and counted. Export from a bot's or channel's menu, its profile's **Sharing** tab, or Settings →
  Sharing (**Export everything**). **Import** (the sidebar's Library **+**) reads a file, a folder of
  Crew files, or a public GitHub link (a file, a folder or a repository), then shows a review of what
  will be added. An import always adds new bots and channels (renamed on a clash), gives them no
  connector access, uses the account's default model when a file's model is unavailable, and keeps
  their skills off until you turn them on in the bot's **Sharing** tab. **Templates** lists ready-made
  teams and bots bundled with the app and the ones you saved with **Save as template**; choosing one
  goes through the same review; **+ > Templates…** opens it (**+ > Ready-made bots…** is the bot gallery).
  **Apps** shows each connected app and which bots may use it. **Export conversation** saves a chat as
  Markdown and **Copy conversation as Markdown** puts it on the clipboard; both keep each tool's output
  in a fence it cannot close (the first 4,000 characters). A chat's export card that fails to save or
  update says why, with **Try again**.
- **Publishing and chat exports.** A bot asked to export itself, its channel or the team answers with a
  card holding the file's details and its actions: save the file, keep it as a template, update or
  delete what was saved, and publish to your own GitHub repository through your GitHub connector (on a
  new branch with a pull request, or straight to a branch; a file that had credential-like text is
  refused until the source is fixed; "Upload by hand" opens GitHub's upload page instead). Importing a
  GitHub link from a private repository reads it through the same connector. A new bot can start from
  a bundled or saved bot (**Start from** in the New bot editor: the Ready-made bots, then your saved
  templates); an import that fails part way removes
  everything it created and restores what it changed. The starter crew on the empty screen is the
  bundled "Launch team" template.
- **Asking for an app.** A bot that needs an app it does not have calls `request_connector`; the chat
  shows a card that connects the app with its usual flow, gives that bot access, and continues the
  conversation. The bot never sees a sign-in or a key.
- **Scripts and MCP clients.** Crew listens on a Unix socket readable only by you (its path is in
  `crew/share/control.json` of the app's data folder). Every program has its own key: `exp-code crew
  login` asks the app, which shows an Allow/Deny question naming the program (its process and the
  command that started it, as the program reports them), and on Allow returns a key once; the app keeps
  only its SHA-256 (`crew/share/tokens.json`). Keys are `read` or `control`, last at most 180 days,
  and are listed, made and revoked in Settings → Sharing or with `exp-code crew token`. Runs of bots
  get `EXP_CODE_CREW_BOT_ID` and `EXP_CODE_CREW_RUN_ID`; there the CLI and MCP server use no saved key
  and get a key for that run only, for a bot allowed with `bots allow-control`, after the app asks once
  per run. `exp-code crew serve` starts the app without a window (`--crew-headless`): pairing is off,
  tool requests wait (callers see needs_input), and the CLI that started it holds the only key.
  `exp-code crew help` lists the verbs (`status`, `bots`, `channels`, `new-bot`, `new-channel`,
  `set-model`, `send`, `wait`, `run`, `interrupt`, `events`, `search`, `doctor`, `config backups|restore`
  and more) and exit codes: 0 done, 1 failed or stopped, 2 usage, 3 waits for your input, 4 log in
  again or timed out, 5 not allowed or not reachable, 6 busy, 7 not found, 8 `doctor --data` found a
  problem, 130 interrupted. `send --task new|current|ID [--title TEXT]` picks which of a bot's
  conversations a message goes to (`threads BOT` lists them); `send-channel` sends only to a channel;
  `bots pause|resume --team CHANNEL` acts on that channel's lead and members; `new-bot` and `set-model`
  take `--effort`. `threads archive|unarchive BOT THREAD` puts a thread aside and back, `threads clear BOT
  --yes` deletes the archived ones; `job RUN` shows one run with the teammates it handed work to;
  `events --thread ID|--job RUN` follows one conversation or run; `results --root FOLDER` copies one
  folder of the working folder; `apply --wait-idle DUR` waits until no bot works before applying;
  `start` is `open`. A Bot API turned off answers 403 "The Bot API is off for this bot". A paused bot or channel starts no run from anywhere until resumed. The
  roster is backed up to `crew/backups/` after every change (the newest 20). `exp-code crew mcp` is a
  stdio MCP server with a bounded tool set (health, bots, channels, models, messages, send (to a new,
  current or named conversation of a bot), a bot's conversations, wait,
  interrupt, search, create and edit bots and channels, set a model, export); Settings → Sharing shows
  its configuration. `--data-dir` (or `EXP_CODE_DESKTOP_DATA`) picks the app's profile.
- **Where the CLI keeps its key.** A bot's shell runs as you, so it can read any file the CLI can,
  including an owner-only one. On macOS `exp-code crew login` therefore saves the key in your login
  keychain (service `exp-code-crew`, account `<profile>:<key id>`) with no trusted application, and
  `~/.exp-code/crew-logins.json` keeps only the key's id, name and scope. Every command that uses the
  saved key shows the macOS keychain prompt; it names `security`, the tool the CLI reads with, not the
  program behind it. Click Allow, never Always Allow: Always Allow lets any later reader, a bot's
  shell included, take the key without asking. A prompt you did not expect means something else is
  reading the key: click Deny. A key an older version left in the file moves into the keychain the
  next time it is used (the CLI says so once), and `exp-code crew logout` removes the keychain item.
  On a Mac with no one at the screen to answer the prompt (ssh, CI), use `--token-file` or
  `EXP_CODE_CREW_TOKEN`, or set `EXP_CODE_CREW_KEYCHAIN=off` to keep the key in the owner-only file.
  On Linux and other systems the saved key stays in that owner-only file: file permissions keep other
  users out, but not a bot's shell, which runs as you, and nothing in the CLI changes that. There,
  prefer a short-lived key from `exp-code crew token create NAME --out FILE --expires 1d` used with
  `--token-file FILE`, with the file outside the folders bots work in (this keeps it out of their way,
  it does not stop a bot that searches your home folder), and delete the file or run `exp-code crew
  logout` when you are done. The app side keeps no key in the clear: paired keys are stored as SHA-256 hashes, Bot API keys
  as SHA-256 hashes, and secrets typed on a chat's secure card are encrypted with the operating
  system's credential encryption.
- **Computer use (this Mac).** A bot's **Screen** tab sets where it works: no computer, **Let it choose**
  (it picks this Mac or its private sandbox per conversation with `computer_select`), **This Mac**, or a
  **private sandbox**. A chat can be pinned to a computer (or to none) from the menu under its message
  box; the pin wins over the bot's setting. This Mac also needs **Settings → Computer use** turned on
  (it starts off) and macOS's **Screen Recording** and **Accessibility** permissions for the app; the tab
  shows each one that is missing with **Open System Settings**, and the tools refuse until both are
  granted. The bot then sees a display (`computer_screenshot`, any display; `computer_displays` lists
  them; the tab picks the one it looks at first) and acts on it: click (a button, link or menu item is
  pressed through accessibility without moving your pointer), move, drag, scroll, type, press keys, open
  an app or a web page, wait. Each kind of action asks once per chat, naming what it touches; **Deny**
  skips it. Each action returns a fresh picture to the model; a picture taken while you take the screen is
  dropped. Pictures are kept per chat (the latest 120) under `crew/computer/frames/` and fold into one
  card of steps under the turn; select one to step through the chat's pictures. A bot whose model the
  catalog says takes no pictures gets no screen tools (the Screen tab can allow it for one chat). One bot uses the
  screen at a time. **Take control** (Screen tab, full-screen watch or the menu-bar item) holds every
  tool of a This-Mac bot, its shell and files included, until **Hand back**; an action that waited is not
  run, and the bot is told to look again. A bot can ask you to take over for a sign-in, a check, a
  payment or an approval (`request_hand_off`), and a bot without a computer can ask for one
  (`request_computer`, which you approve). **⌘⇧Esc** from any app, the stop button in the chat header,
  the menu-bar item or **Settings → Computer use → Stop now** stops every bot's computer use and ends
  their runs as stopped. While a bot uses the screen a menu-bar item names it, and a small mark shows
  where it clicks. **Watch** shows a live picture while the tab is open; **Point and ask** captures the
  screen, lets you drag over a part, and sends your question with the whole picture and the part cut out.
  The Access section turns a bot's shell commands off. Settings lists every computer action bots took,
  who works where, and the saved steps.
- **From any app.** With **Point and ask from any app** on, hold **⌃⌥** over something (move while
  holding for a trail): the display under the pointer is captured, the element under it named, and a box
  beside the pointer asks the bot open in the app; the same box shows the reply as it streams, with Open in
  app and Stop. With **Show and tell** on, triple-tap **⌃** (or press **Record** in the Screen tab) to
  record a video and a picture a second of what you do, again to stop, then say what the bot should do
  with it. **With my voice** also records the microphone and transcribes it through the gateway's
  speech-to-text model; the video is kept per chat and plays from the Screen tab.
- **Local apps.** The shell records each command's process group, so the Screen tab lists servers a bot
  started that still listen (`localhost:<port>`) with Open and Stop.
- **Saved steps.** A turn's card can save its successful computer actions under a name; the Screen tab
  runs them again without the model, bots run them with `computer_run_steps`, and a step that no longer
  fits hands the task to the bot. **Repeat computer tasks without the model** in Settings turns this off.
- **Native helper.** On macOS the build compiles a small helper from our own Swift source
  (`agent/desktop/src/native/macos/crew-helper.swift`, Apple frameworks only) for held keys, the pointer,
  accessibility and input; a watchdog restarts it. Without it, input goes through `/usr/bin/osascript`.
  Nothing else is bundled, and nothing leaves the computer except the pictures, which go to the bot's
  model through the gateway. On Linux, This computer works in an X11 session with `xdotool` installed and
  refuses on Wayland. `EXP_CODE_DESKTOP_COMPUTER=stub` replaces the screen with a simulated one (tests);
  `EXP_CODE_DESKTOP_NATIVE_HELPER=off` turns the helper off; in a headless test run an absolute path names a
  stand-in helper (`agent/desktop/tests/fixtures/fake-native-helper.mjs`).
- **Private sandbox.** With Docker Desktop, Podman or Apple's `container` running, a bot set to **Private sandbox** gets its own
  Debian desktop (created from its Screen tab, mounting its own folder at `/work` plus any folders you
  share). It runs commands there with `sandbox_exec` (in the background for servers, checked with
  `sandbox_exec_status`) and uses the same screen tools on its desktop. **Open desktop** shows it in a
  viewer window. Crew installs no runtime and uses no hosted computer.
- **Bot browser.** A bot's **Browser** tab shows its own local Chromium live (or, with **Show pages
  natively**, the front tab's address in a native view), with tabs, an address bar, Take control, page
  cards, profiles, signed-in sites and sign-in import from Chrome, Edge, Brave, Firefox and Safari. Pop out
  opens it in an always-on-top window. The user's own Chrome stays reachable through browser access.
  Extensions installed in a bot's browser profile stay off unless the bot's **Run browser extensions**
  switch is on; a profile several bots share runs them only when every one of those bots allows it.
  A browser nobody watched or used for **Close unused browsers after** closes; **Open it again** reopens
  its pages (`EXP_CODE_DESKTOP_BROWSER_MINUTE_MS` shortens that minute in tests). While a bot acts it
  holds the browser ("Nova has control"), and Take control waits for its step.
- **Extending.** Crew features add IPC handlers, data folders, bot tools, lifecycle hooks and renderer
  slots from their own files. See `agent/desktop/src/renderer/crew/EXTENDING.md`.

## Connectors

Open your account menu and choose **Settings → Connectors**. The directory lists GitHub, Slack, and the hosted MCP servers of services such as Linear, Notion, Sentry, Atlassian, Stripe, Supabase, Cloudflare, and GitLab. Search by name or filter by category, then choose **Connect** and authorize exp-code in your browser. GitHub shows a short device code in Settings. When you return, the connector moves to **Connected** and shows your GitHub login, your Slack workspace and user, or the server it signed in to. A few documentation servers, such as DeepWiki and Microsoft Learn, need no sign-in and connect at once.

### Your MCP servers

Under **Your MCP servers**, choose **Add custom connector** and paste what the server's guide gives you: its URL, a `claude mcp add` or `add-json` line, an `npx`, `uvx`, `docker run` or `node` command, or an `mcpServers` (or VS Code `servers`) block, including several servers at once. **Edit details** shows every field: a name, **Run a command** (command, arguments one per line, or a JSON list when an argument is empty, has surrounding spaces or spans lines, so pasted arguments are kept exactly; environment variables) or **Connect to a URL** (Streamable HTTP or the older SSE, plus headers), a call time limit of 1 to 60 minutes (one minute unless set), a result size limit (40,000 characters unless set; 0 never trims), and an optional sign-in app (client ID, secret, scopes, redirect URI) for servers that do not allow dynamic registration. A header that carries a credential (Authorization, an API key, a token, a cookie) means the server authenticates with your headers; other headers, such as a tenant or routing id, are sent alongside the server's own browser sign-in.

- A command server starts with only the variables you give it plus a minimal `PATH` and `HOME`; the app's own settings and gateway key never reach it, and names starting with `EXP_`, `AGENT_` or `ELECTRON_` are refused. Its error output is never shown.
- Header and variable values are stored encrypted and never shown again; a saved one left blank on **Edit** is kept. `$VARIABLE`, `<token>` and `YOUR_API_KEY` placeholders are never saved as written.
- A new server is tested (started or connected, tools listed) and turns on once it answers, showing its tool count. If the test fails it stays **saved but off** with the reason and **Try again**; a 401 or 403 to its keys offers **Fix the keys**. The switch on each row turns a server off (it is never started) or on (tested first). Command servers that are on are checked again in the background (failed ones every 30 minutes, all every 6 hours).
- A server brought in by an import arrives off with its key values left out. **Brought in** says per server whether it **Needs a key** or **Needs a sign-in**; **Connect** asks for exactly the missing header or variable values in that row (or signs in) and says **Connected** once it answers. Later, its row in Settings says "Needs Authorization to start." with **Add the key**. For an `Authorization` header you can paste only the key: the `Bearer` scheme is added.
- A server that signs you in through the browser (or a directory connector) says so under its row when the sign-in is declined or fails ("Notion didn't connect because the sign-in was declined."), with **Connect** beside it. It shows **Open sign-in page** while it waits and accepts a pasted redirect address when the browser runs on another computer. **Disconnect** revokes its tokens where the server offers revocation.
- In Crew, each server's row says which bots use it ("Only for Nova", "Used by ...") and, for a command server, that it runs on this computer. A bot can add a server you named in your message (saved off), but only at a public https address: a URL on this computer, `.local`/`.internal` names, or a name that resolves to a loopback, private, shared or link-local address is refused, and you add such a server yourself. A bot's settings offer **Copy access to other bots** for an app it uses (its accounts and **Always allow** tools).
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
