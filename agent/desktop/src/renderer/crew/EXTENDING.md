# Extending Crew

A Crew feature (triggers, channels' memory, sharing, voice, ...) lives in its own files. It adds
itself to registries; it does not edit shared components. A feature touches exactly two shared
lines:

- `agent/desktop/src/main/crew-features/index.ts`: its host module in `crewFeatures`.
- `agent/desktop/src/renderer/crew/features/index.ts`: `import "./<feature>.js";`

Preload, `shared.ts`, `CrewApp.tsx` and the runner never change per feature.

## Host side (Electron main)

`defineCrewFeature<Api>({...})` from `main/crew-features/types.ts`:

| Field | What it does |
|---|---|
| `id` | Lowercase, up to two hyphens. Names the IPC channels (`desktop:crew-<id>:<handler>`), the data folder (`<app data>/crew/<id>/`) and the extensions key. |
| `title` | Shown on approvals of the feature's tools and in its errors. |
| `handlers` | Renderer-callable actions, `(ctx, ...args) => result`. Arguments are `unknown`: check them. |
| `tools(plan, ctx)` | Tools the run's bots may call (`CrewTool`), served over the run's host pipe; teammates get them too. |
| `instructions(plan, ctx)` | Text appended to the run's standing instructions. |
| `holdSend(plan, ctx)` | Return true to keep a message instead of running it; send it later with `ctx.send`. Paused bots need no feature: the run scheduler keeps their messages. |
| `capped(plan, ctx)` | Return true while a spend cap keeps this message waiting: it waits in the run scheduler's one queue with the reason `cap` and starts once no feature says so (call `ctx.app.queue.wake()` when a cap changes). Synchronous and fast; the shell uses it. |
| `toolPolicy(plan, ctx)` | Which tools the run may list and call: `{ allow?, deny?, scopes?, maxToolCalls? }` (names or `prefix*`; `src/runner/tool-policy.ts`). Covers the runner's own tools, connectors and every feature's tools. Features merge: allow lists intersect, deny lists add up, the lowest `maxToolCalls` wins; `{ allow: [] }` lists no tools. A thrown error stops the message. |
| `model(plan, ctx)` | A model for this run instead of the speaker's own (the last feature naming one wins). |
| `media(plan, ctx)` | Default media models and speech voice for the run's media tools (`RunSpec.media`); later features win per field. |
| `context(plan, ctx)` | Text recalled for this message (relevant memory, for example). It goes before the user's message in the model's input, for this turn only; the transcript shows the user's own words and the system prompt stays byte-stable for prompt caching. |
| `teammateInstructions(plan, teammate, ctx)` | Text added to a teammate's instructions when the answering bot can delegate to it (its memory, for example). |
| `teammateExcludedTools(plan, teammate, ctx)` | Tools of the run a teammate may not use. Teammates run with the lead's tools, so a per-bot permission (editing team files) is withheld here from a teammate whose own setting is off. |
| `migrateExtension(value, kind)` | Rewrites the feature's data on each bot and channel at startup. |
| `dispatch(message, ctx)` | Takes a message sent to a channel instead of the roster's single run (the `rooms` feature runs rounds). Resolve true once taken. |
| `chiefTeam(chief, bots, ctx)` | Who the crew's Chief of Staff hands work to, from `bots` (every other active bot): `{ teammates, departments }`, where `departments` names each teammate's department and whether it is that department's chief. The departments feature answers with each department's chief; null keeps every bot. The first feature that answers wins. |
| `onReady`, `onRunStart`, `onRunEnd`, `onRunEvents`, `onRemoved`, `onConversationDeleted` | Lifecycle hooks; `onRunEvents` gets each Crew run's new events in order. Errors are shown, never fatal. |

`ctx.app` (`CrewAppServices`): `search(query, { limit, conversationId })` over every conversation's
message text, `renameConversation`, `setMainThread`, `newThread`, `waitForRun` (the next end of a
conversation's run and its final answer), `models()` and `postInbox` (an item in the user's inbox), `queue` (the run scheduler's one queue of
waiting messages: `list`, `cancel`, `adopt` for an older queue's messages, `wake`) and `pause` (the
one pause state: `bot(id, paused)` and `all(paused)`, the roster's flags).

`ctx` (`CrewFeatureContext`): `readJson(file, fallback)`, `writeJson(file, value)` (files named
like `items.json`, written atomically and owner-only), `roster()`, `chatFor(conversationId)`,
`setExtension(chat, value)` (saves `extensions[<id>]` on a bot or channel), `emit(name, payload)`
(to the renderer), `send(chat, prompt)` (starts a run as if the user typed it), `runTurn(request)`
(one member's turn in a channel with its own instructions), `history(conversationId)` (its runs and
events), `stop(conversationId)`, `working(conversationId)`, `connectorSessions(conversationId, signal)`
(the chat's connectors, opened; close them), `workspace(conversationId)`, `workingDirectory(conversationId)`
(a chat's folder) and `gateway()` (the signed-in gateway's base URL, key and trace headers, or null when
signed out, for a feature's own model calls such as voice; models are reached only through it).
`plan.origin` says whether a person or a feature (`ctx.send`) started the run. A feature may show a
sandboxed page in the chat at `exp-code://frame/<feature id>/<uuid>`, served from
`<dataDir>/frames/<uuid>.html` with no network and no access to the app.
`ctx.app` reaches shared app services (`services.ts`): skills, connectors, models, run state,
dialogs (`pickFiles`, `pickSaveTarget`, `confirm`, `reveal`, `openPath`), the gateway and, when the
host has one, `search`. `instructions` may return a promise.
`model(id)` (a catalog model's capabilities, such as `vision`), `localApps(conversationId)` and
`stopLocalApp(conversationId, group)` (servers a chat's commands left listening), `transcribe(audio,
mimeType)` (speech to text through the gateway). A feature's `holdTools(plan, ctx)` holds the run's
tool calls until it resolves (the user took the screen from the bot).

A `CrewTool` has `name` (lowercase and underscores; never one of exp-code's own tools or a
connector prefix), `description`, `parameters` (JSON Schema), `readOnly`, `approval`
(`first-use`, the default, asks once per chat like a connector; `never` for tools that only touch
Crew's own data; `outbound` for a tool that can send data off the computer: it asks every call, and no
approval level or grant skips it) and `run(args, { plan, signal })` returning text, or `{ text, images }` with up to four PNG or JPEG
pictures (base64) the model sees after the text. `plan` (`CrewRunPlan`) names
the chat, the conversation, the answering bot (`speaker`), the channel and the teammates.

Runs are concurrent: one run per conversation, each bot up to its parallel thread limit, and up to
`EXP_CODE_DESKTOP_MAX_RUNS` (default 6) for the app. `ctx.send` goes through Crew's run scheduler
(`main/crew/runs.ts`): when the bot is paused, its conversation is answering or the bot has no free
slot, the message waits in the saved queue and the returned conversation has no new run yet. Hooks
for different chats can interleave.

To tell the person something (a trigger fired, a meeting note is ready), call `notifyCrew({ kind, title,
body, chat })` from `main/crew-features/shell/index.ts`: it applies the app's and the bot's notification
rules, keeps one banner per bot, adds the notice to the feed and opens the chat on click.

Files a finished reply names (Markdown links and pictures, `inline code`, plain paths, a folder as
`out/frames/`) show under it as a gallery (`features/attachments`). The `attachments` host feature
(`AttachmentsApi`: `describe(conversationId, paths)`, `open(conversationId, path)`) resolves each
path only inside that conversation's folder, symlinks included; anything else is left out unread.

Text a person sees comes from `renderer/crew/locales/` (`useT()` in components, `t()` elsewhere; add
keys to `en.ts` and every other pack). A unit test fails on hard-coded English under `renderer/crew/`.

## Native helper (macOS)

`main/crew/native/` wraps one small helper process the build compiles from our own Swift source
(`src/native/macos/crew-helper.swift`, Apple frameworks only, built by `scripts/build.mjs` with the
system `swiftc`; a build without it still works and reports the helper as missing). Features share
it through `nativeHelper()`; it starts on first use.

```ts
import { nativeHelper, onModifierHold, onModifierTaps } from "../crew/native/index.js";

const helper = nativeHelper();
// Held keys from any app: down after holdMs (default 300 ms, exactly these keys), up on release.
const off = onModifierHold(helper, ["control", "option"], { down: () => start(), up: () => finish() }, { holdMs: 250 });
onModifierTaps(helper, "control", 3, () => toggleRecording());   // triple-tap one key
helper.status;               // { status: "running" | "starting" | "restarting" | "stopped" | "unavailable", restarts, problem }
helper.onState((state) => {}); helper.onFlags((held) => {});
await helper.permissions();  // { accessibility, screen } as macOS reports them for this app
await helper.pointer();      // { x, y } in screen points
await helper.element(x, y);  // { app, role, name, value } of the accessibility element there (needs Accessibility)
await helper.press(x, y);    // presses the control there without moving the pointer; false when nothing pressable
await helper.input({ kind: "click", x, y, button: "left", count: 1 }); // also move, drag, scroll, key, type
```

Reading held keys needs no permission; `input` needs Accessibility and fails with a message when
it is missing. A watchdog pings the helper every 5 s and restarts it with backoff when it exits or
stops answering, at most 5 times a minute. Linux has no helper (`status` is `unavailable`).
`EXP_CODE_DESKTOP_NATIVE_HELPER=off` turns it off. Tests construct `new NativeHelper({ path, spawn })`
with a fake process (see `native/helper.test.ts`).

Held keys already taken (holds are exact, so a new hold must not reuse these): Control+Option is
point and ask, Control tapped three times is show and tell, Control+Shift is the voice talk key
(`crew-features/voice-talk-key.ts`, on when Settings > Voice > Talk from any app is on).

## Renderer side

Each slot is a registry in `renderer/crew/slots/`; register entries at the top level of the
feature's file. Every entry has a unique `id` and an optional `order` (default 100).

| Slot (file) | Entry | Where it shows |
|---|---|---|
| `sidebarSections` (`sidebar.ts`) | `render(view)` | Sidebar, below Bots and Channels. `Section` from `CrewSidebar.tsx` gives the same heading. |
| `rowMarks` (`sidebar.ts`) | `useMark(chat)` (a hook) returning `{ label, node }` or null | A quiet mark at a bot row's end, beside the pin (a cloud bot's cloud and state). |
| `messageRenderers` (`messages.ts`) | `toolRenderer({ tool, render })` or `eventRenderer({ event, render })` | Cards in the transcript. A tool with a renderer leaves the "Work completed" list. |
| `promptRenderers` (`prompts.ts`) | `render({ turn, prompt, bubble, view })` | A turn's user message; return `bubble` for turns the feature does not own. |
| `profileTabs` (`profile-tabs.ts`) | `label`, `appliesTo: ["bot" \| "channel"]`, `place: "panel" \| "settings" \| "work"`, `usePanel?`, `openWork?`, `keywords?`, `render({ chat, bot, channel, view })` | A page of a bot or channel, drawn where `place` says. `panel`: the right-hand panel, which is about what the bot or channel is doing (Activity, Threads, Files; a tab labelled like one of the panel's own is drawn inside it). `settings`: a section of its settings behind the panel's gear, in one searchable list with the built-in sections (`order` places it; a section with a built-in id folds into it); `usePanel` (a hook) makes it a live panel tab too while it returns true (Screen while the bot uses a computer). `work`: a work view, listed in the panel's "..." menu and in Cmd+K ("Open Board for Nova"); `openWork` opens the feature's own filtered page, else the Workspace draws `render` on a page of its own. `openProfileTab(id)` opens a page wherever it lives (`"about"` is the settings' overview). e2e: `tests/crew-profile-tabs.ts` (`openProfileTab`, `openBotSettings`, `openChannelSettings`, `openWorkView`). |
| `inboxSections` (`inbox.ts`) | `render({ view, query, close })`, `useUnread?()` (a hook), `markAllRead?()` | Sections of the Inbox panel below what needs the person (the shell's notifications, for example). The Inbox is the window's one inbox and the sidebar's Inbox row its one entry point; `useUnread` counts on that row and Mark all as read reaches `markAllRead`. |
| `activityCards` (`activity-cards.ts`) | `render({ bot, view })` | Cards in a bot's Activity tab under Now and Waiting (automations, waiting to happen, computer, try asking). A card returns null when it has nothing to show. |
| `composerAccessories` (`composer.ts`) | `render({ chat, view })` | Beside the model name under the message box. |
| `composerMenuItems` (`composer.ts`) | `label()`, `hint?()`, `icon?`, `run({ conversationId })` | Rows of the message box's "+" menu after Attach and Goal (Review security reports). |
| `composerBanners` (`composer.ts`) | `render({ chat, view })` | Strips above the message box, above any tool review (a call in progress, attached pictures). |
| `messageFooters` (`messages.ts`) | `render({ turn, text, running, speaker, view })` | Under a reply, after its text (read aloud, a call's row). |
| `headerActions` (`header.ts`) | `render(view)` | Window header, right of the chat's name. |
| `settingsSections` (`settings.ts`) | `label`, `render(view)` | Settings, after the app's own sections. |
| `chatMenuItems` (`chat-menu.ts`) | `label`, `appliesTo` (default bots), `hidden?`, `run(record, view)` | A bot's or channel's context menu (right click or the row's "...") . |
| `chatHeadingItems` (`chat-menu.ts`) | `label(view)`, `appliesTo`, `icon?`, `disabled?`, `run(view)` | The open chat's menu in the window header, after Find, Compact and the Inspector (a channel's call). |
| `overlays` (`overlays.ts`) | `render(view)` | Over the whole window. |
| `composerAddons` (`composer.ts`) | `placeholder({ chat, view })`, `render({ chat, view, input, value, setValue })` | Above the message box with access to the field (an @ menu, a send mode); the first placeholder returned wins. |
| `composerGoals` (`composer.ts`) | `applies({ chat, view })`, `start(text, { chat, view })` | Runs "Work until done" and `/goal` for the chats it owns (automations' goals for bots); without one the goal is sent as a message. |
| `turnDecorations` (`turns.ts`) | `hidePrompt`, `text`, `above`, `below` (each gets `{ turn, running, view }`) | Around each turn of the transcript. |
| `timelineSources` (`turns.ts`) | `rows(view)` returning `{ key, at, node }` | Rows of the transcript that belong to no turn, merged with the turns by time. |
| `templateExporters` (`features/departments/templates.tsx`) | `label`, `export(template, { department, view })` | The formats of a department's "Save as template". The lowest `order` is the default: the sharing feature's Crew file (`features/share/department-exporters.ts`). |
| `messageMenuItems` (`message-menu.ts`) | `label(props)`, `appliesTo` (`bot`, `user`; default both), `hint?`, `icon?`, `danger?`, `hidden?(props)`, `run(props)` | A message's "..." and right-click menu, before Copy message ID. `props` (`MessageMenuProps`): `side`, `turn`, `text` (the reply or what the person typed), `speaker`, `chat`, `conversationId`, `running`, `view`. Labels are functions so they follow the language. |
| `composerChips` (`composer.ts`) | `use({ chat, view })`, a hook returning `{ key, label, title?, icon?, text?, remove(), sent?() }[]` | Chips beside the model chip. A chip's `text` goes before the message when it is sent (and makes an empty box sendable); `sent` runs after, `remove` on its x ("Take {label} out of the message"). |
| `emptyStates` (`empty.ts`) | `render({ chat, bot, channel, view })`, `appliesTo` (default both), `replace?` | An empty chat: lines under the chat's own empty line, or (with `replace`) the first one that renders takes its place. |
| `sidePanes` (`side-panes.ts`) | `title(props)`, `render(props)`, `actions?(props)`, `closeLabel?(props)` | A resizable pane beside the chat column ("Resize panel"), like the file pane. `openSidePane(conversationId, id, payload)` opens it (one per conversation, remembered when the person comes back), `closeSidePane(conversationId, id?)` closes it and gives focus back to what opened it. Opening it closes the Activity panel, and the Activity panel closes it. A file of the chat's own folder is the `chat-file` pane: `openFilePane(conversationId, path)` from `chat/cards`; the knowledge features add `files-preview` (a Files root) and `media` (`openMediaBeside(conversationId, item, items?)`, which steps through `items` or the chat's media). `props`: `chat`, `conversationId`, `payload`, `view`, `close()`. |
| `slashCommands` (`slash.ts`) | `use({ chat, view })`, a hook returning `{ name, description, hint?, tag?, icon?, takesText?, refusesAttachments?, run?(text) }[]` | The message box's "/" menu, after the built-in commands and before the skills. With `run`, "/name rest" runs it instead of sending (refused with `refusesAttachments` when the message has attachments); without, picking the row writes "/name " and the message is sent as written for the host to read (a saved workflow). |
| `paletteCommands` (`palette.ts`) | `label(view)`, `keywords?(view)`, `hidden?(view)`, `run(view)` | Rows of the command palette's Commands group (⌘K / Ctrl+K), after the app's own; `run` runs after the palette closed (Skills opens the Skill Finder). |
| `mapCardExtras` (`map.ts`) | `render({ bot, view })` | A bot's card on the Team map, under its name (the computer feature's small live screen). |

`view` (`CrewView`, also `useCrewView()`): the roster, the app state (`active`, `queued`, `limit`),
the open chat, its turns, waiting tool reviews, `activity(chat)` (working, queued, awaiting
approval, unread), `select`, `refresh`, `report`, `insert` (text into the message box),
`openSettings(chat)` (a bot's or channel's editor) and `confirm({ title, body, action, danger })`
(the app's own confirm dialog; never `window.confirm`).

`renderer/crew/chat/commands-bus.ts` reaches the open chat from a header or menu: `requestChat({
type, conversationId })` (find, close-find, reveal, toast, ...; a toast goes to the window's one toast stack, with Undo; a chat showing another conversation
ignores a request that names one), and `useFindState(conversationId)` says whether a chat of it is on
screen and has its find bar open. A channel's feed makes its open thread the window's selection, so
`view.conversationId` (and every header action) follows the thread panel.
The `use` slots (`composerChips`, `slashCommands`) are hooks: the chat calls every entry once per
render in registration order, so register them at the top level only.

Keyboard shortcuts are one registry, `renderer/crew/palette/shortcuts.ts`: the window's key listener,
the Cmd/Ctrl+/ sheet, Settings > Help and the app menu all read it. A feature adds one with
`registerCrewShortcut({ id, group, label, keys, matches, run, accelerator? })` at the top level of its
file (`label` is a locale key; `run({ event, index, view, shell })` returns false to leave the press
alone). Never add a second window keydown listener for a shortcut. App menu items show
`crewMenuAccelerators` (`src/crew-shortcut-accelerators.ts`) without registering them and send the
shortcut's id, so a press runs once; a unit test checks each accelerator matches its entry.

`renderer/crew/view.tsx` also has `crewFeature<Api>(id)` (a typed client: each call goes through
the one generic `window.desktop.crew.invoke(feature, name, ...args)`), `useCrewFeatureEvent(id,
name, listener)` and `extensionOf<T>(record, id)`.

## Data model

`roster.json` is versioned (`version: 3`). To change its format, add a migration to
`rosterMigrations` in `main/crew-roster.ts` and bump `ROSTER_VERSION`; never edit a released one.
Feature data does not need a roster migration: it lives in `extensions[<feature id>]` on each bot
and channel (at most about 200 KB per record) and changes shape through `migrateExtension`.
Larger or many-record data belongs in the feature's own files under `ctx.dataDir`.

A bot's or channel's working folder changes through `window.desktop.crew.setFolder(chat, folder)`
(`{ kind: "project", path }` or `{ kind: "private" }`); it is refused while the chat works.

Bots: `name`, `role`, `personality`, `model`, `color`, `avatar` (`initial` or an `image` data
URL), `pinned`, `hidden`, `unread`, `paused`, `archivedAt`, `conversationId` (the main conversation),
`threads` (its other conversations), `settings` (reasoning effort, backup models, thread limit,
reply style, tool approval, working folder), `extensions`. A `CrewChat` for a bot may name a
`thread`. `settings.approval` (`{ level: "ask" | "edits" | "full", allowlist }`) is the bot's one
tool approval: its chats and threads use it, a channel uses its answering bot's (the lead until a
member answers), and teammates it delegates to work inside its run at its level. The chip under the
message box and the Permissions section of the bot settings panel are the same control
(`BotApprovalSettings` / `ApprovalLevelPanel`); saved "Always allow" grants are per-tool exceptions
beside it. Do not keep an approval level in a feature's extension. Records are in sidebar order. Voice settings, for example,
belong in a voice feature's `extensions.voice`. Channels: `name`, `leadId`, `memberIds` (up to
seven), `instructions` (shared by every member), `folder` (a project folder or a private one,
fixed at creation), `responder` (`lead`, `mentioned` or `auto`), `pinned`, `unread`,
`extensions`. Ids are stable UUIDs. `duplicateBot` copies a bot's profile, skills, connectors and
extensions into a new bot with an empty conversation.

## Worked example: hello

`main/crew-features/hello.fixture.ts` and `renderer/crew/features/hello.fixture.tsx` are a
complete feature, kept as test fixtures (`main/crew-features/host.test.ts`,
`renderer/crew/slots/slots.test.tsx`, and the end-to-end tool test in `main/service.test.ts`).

Host module:

```ts
export interface HelloApi { greet(name: string): Promise<string>; count(): Promise<number> }

export const hello = defineCrewFeature<HelloApi>({
  id: "hello", title: "Hello",
  handlers: {
    greet: async (ctx, name) => {
      if (typeof name !== "string" || !name.trim()) throw new Error("Say whom to greet.");
      const { count } = await ctx.readJson("greetings.json", { count: 0 });
      await ctx.writeJson("greetings.json", { count: count + 1 });
      ctx.emit("greeted", { name });
      return `Hello, ${name.trim()}!`;
    },
    count: async (ctx) => (await ctx.readJson("greetings.json", { count: 0 })).count,
  },
  tools: (plan, ctx) => [{
    name: "hello_wave", description: "Wave at the user.", approval: "never",
    parameters: { type: "object", properties: {} },
    run: async () => {
      await ctx.setExtension({ kind: "bot", id: plan.speaker.id }, { waves: 1 });
      return `${plan.speaker.name} waved.`;
    },
  }],
});
```

Renderer module (a real feature registers at the top level and is imported from
`features/index.ts`):

```tsx
const api = crewFeature<HelloApi>("hello");
sidebarSections.register({ id: "hello", render: () => <Section title="Hello">...</Section> });
profileTabs.register({ id: "hello", label: "Hello", appliesTo: ["bot"], place: "panel",
  render: ({ bot }) => <p>{bot?.name} waved {extensionOf<{ waves: number }>(bot, "hello")?.waves ?? 0} times.</p> });
messageRenderers.register(toolRenderer({ id: "hello-wave", tool: "hello_wave",
  render: ({ tool }) => <section className="crew-handoff">{tool.output}</section> }));
chatMenuItems.register({ id: "hello", label: "Say hello",
  run: async (record, view) => view.report(await api.greet("name" in record ? record.name : "")) });
```

## Design bar

Use the app's tokens and classes. Radii are 6px for controls and 10px for surfaces. No rounded
element with a border on one side only, no bordered card inside a bordered card, no gradients,
emoji or rows of pills.
