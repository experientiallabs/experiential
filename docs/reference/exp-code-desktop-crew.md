# Exp Desktop Crew

Crew is the team-of-bots view of [Exp Desktop](./exp-code-desktop.md). This page covers what it does;
install, sign-in, connectors and builds are in the main page.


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
  1.5 seconds (4 seconds for the first pick of a session or after five idle minutes, when the connection
  is cold) and the lead answers when it is less than 60% sure; when the pick runs out of time, the lead's
  reply carries a small mark in its header that says so on hover. The member you last named alone keeps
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
  models come from the gateway's callable listing with modalities (`GET /api/v1/models`: text in and
  audio out is speech, audio in and text out is listening), Deepgram's `deepgram-aura-2` and
  `deepgram-nova-3` first. Settings > Voice can pick other listening models the key lists; speech
  offers only models whose voices the app has (Aura's), so a voice is never sent to another
  provider's model. Dictation listens on Nova-3 when the key has it. Every reply has a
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
