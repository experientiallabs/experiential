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
| `migrateExtension(value, kind)` | Rewrites the feature's data on each bot and channel at startup. |
| `onReady`, `onRunStart`, `onRunEnd`, `onRemoved`, `onConversationDeleted` | Lifecycle hooks. Errors are shown, never fatal. |

`ctx` (`CrewFeatureContext`): `readJson(file, fallback)`, `writeJson(file, value)` (files named
like `items.json`, written atomically and owner-only), `roster()`, `chatFor(conversationId)`,
`setExtension(chat, value)` (saves `extensions[<id>]` on a bot or channel), `emit(name, payload)`
(to the renderer), `send(chat, prompt)` (starts a run as if the user typed it) and
`stop(conversationId)` (ends a run as stopped).

A `CrewTool` has `name` (lowercase and underscores; never one of exp-code's own tools or a
connector prefix), `description`, `parameters` (JSON Schema), `readOnly`, `approval`
(`first-use`, the default, asks once per chat like a connector; `never` for tools that only touch
Crew's own data) and `run(args, { plan, signal })` returning text, or `{ text, images }` with up to four PNG or JPEG
pictures (base64) the model sees after the text. `plan` (`CrewRunPlan`) names
the chat, the conversation, the answering bot (`speaker`), the channel and the teammates.

Runs are concurrent: up to `EXP_CODE_DESKTOP_MAX_RUNS` (default 6) conversations work at once, one
run per conversation; later starts wait in a queue. Hooks for different chats can interleave.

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

## Renderer side

Each slot is a registry in `renderer/crew/slots/`; register entries at the top level of the
feature's file. Every entry has a unique `id` and an optional `order` (default 100).

| Slot (file) | Entry | Where it shows |
|---|---|---|
| `sidebarSections` (`sidebar.ts`) | `render(view)` | Sidebar, below Bots and Channels. `Section` from `CrewSidebar.tsx` gives the same heading. |
| `messageRenderers` (`messages.ts`) | `toolRenderer({ tool, render })` or `eventRenderer({ event, render })` | Cards in the transcript. A tool with a renderer leaves the "Work completed" list. |
| `profileTabs` (`profile-tabs.ts`) | `label`, `appliesTo: ["bot" \| "channel"]`, `render({ chat, bot, channel, view })` | Tabs beside About in the right panel. |
| `composerAccessories` (`composer.ts`) | `render({ chat, view })` | Beside the model name under the message box. |
| `headerActions` (`header.ts`) | `render(view)` | Window header, right of the chat's name. |
| `settingsSections` (`settings.ts`) | `label`, `render(view)` | Settings, after the app's own sections. |
| `chatMenuItems` (`chat-menu.ts`) | `label`, `appliesTo` (default bots), `hidden?`, `run(record, view)` | A bot's or channel's context menu (right click or the row's "...") . |
| `overlays` (`overlays.ts`) | `render(view)` | Over the whole window. |

`view` (`CrewView`, also `useCrewView()`): the roster, the app state (`active`, `queued`, `limit`),
the open chat, its turns, waiting tool reviews, `activity(chat)` (working, queued, awaiting
approval, unread), `select`, `refresh`, `report` and `insert` (text into the message box).

`renderer/crew/view.tsx` also has `crewFeature<Api>(id)` (a typed client: each call goes through
the one generic `window.desktop.crew.invoke(feature, name, ...args)`), `useCrewFeatureEvent(id,
name, listener)` and `extensionOf<T>(record, id)`.

## Data model

`roster.json` is versioned (`version: 2`). To change its format, add a migration to
`rosterMigrations` in `main/crew-roster.ts` and bump `ROSTER_VERSION`; never edit a released one.
Feature data does not need a roster migration: it lives in `extensions[<feature id>]` on each bot
and channel (at most about 200 KB per record) and changes shape through `migrateExtension`.
Larger or many-record data belongs in the feature's own files under `ctx.dataDir`.

Bots: `name`, `role`, `personality`, `model`, `color`, `avatar` (`initial` or an `image` data
URL), `pinned`, `hidden`, `unread`, `conversationId`, `extensions`. Voice settings, for example,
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
profileTabs.register({ id: "hello", label: "Hello", appliesTo: ["bot"],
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
