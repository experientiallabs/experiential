import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { checkedInstallUrl, linkFor, parseCrewLink, resolveCrewLink, rosterChatFor } from "./deep-links.js";
import { diagnosticsBundle, scrub, ShellLog } from "./diagnostics.js";
import { periodEnd, periodStart, SpendLedger } from "./ledger.js";
import { CrewNotifier, type NotifierDeps } from "./notifications.js";
import { KeepAwake } from "./power.js";
import { runWithSecrets } from "./run-command.js";
import { applyChange, checkedCap, defaultSettings, extensionOf, normalizedSettings } from "./settings.js";
import { trayMenu, type TrayModel } from "./tray.js";
import { parseEnv, redact, SecretVault } from "./vault.js";
import type { CrewRoster } from "../../../shared.js";
import { botFields } from "../../../crew-bot.fixture.js";

const BOT = "11111111-1111-4111-8111-111111111111";
const CHANNEL = "22222222-2222-4222-8222-222222222222";
const CONVERSATION = "33333333-3333-4333-8333-333333333333";
const roster = (): CrewRoster => ({
  bots: [{ id: BOT, name: "Ada", role: "", personality: "secret persona", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false, unread: true, conversationId: CONVERSATION, createdAt: 0, ...botFields(), extensions: { shell: { paused: true } } }],
  channels: [{ id: CHANNEL, name: "Team", leadId: BOT, memberIds: [], instructions: "hush instructions", folder: { kind: "private" }, responder: "lead", pinned: false, unread: false, conversationId: "44444444-4444-4444-8444-444444444444", createdAt: 0, ...botFields(), extensions: {} }],
});

describe("settings", () => {
  it("fills damaged settings with defaults and checks changes field by field", () => {
    expect(normalizedSettings({ notifications: { sound: "loud" }, language: "xx", appCap: { credits: -1, period: "day" } })).toEqual(defaultSettings());
    const next = applyChange(defaultSettings(), { notifications: { done: false }, language: "de", userName: " Sam\u0007 " });
    expect(next.notifications.done).toBe(false);
    expect(next.notifications.needsYou).toBe(true);
    expect(next.language).toBe("de");
    expect(next.userName).toBe("Sam");
    expect(() => applyChange(defaultSettings(), { notifications: { bogus: true } })).toThrow(/Unknown setting/);
    expect(() => applyChange(defaultSettings(), { language: "klingon" })).toThrow();
    expect(() => applyChange(defaultSettings(), { secret: 1 })).toThrow(/Unknown setting/);
  });
  it("accepts caps in credits per day, month or in total", () => {
    expect(checkedCap({ credits: 5.005, period: "day" })).toEqual({ credits: 5.01, period: "day" });
    expect(checkedCap(null)).toBeNull();
    expect(() => checkedCap({ credits: 0, period: "day" })).toThrow();
    expect(() => checkedCap({ credits: 5, period: "week" })).toThrow();
    expect(extensionOf({ notify: "off", cap: { credits: "x" }, paused: "yes" })).toEqual({ notify: "off" });
  });
});

describe("spend ledger", () => {
  it("adds the gateway's charges in credits and checks caps by window", () => {
    const ledger = new SpendLedger();
    const now = new Date(2026, 5, 15, 12).getTime();
    ledger.begin({ runId: "r1", conversationId: CONVERSATION, chat: { kind: "bot", id: BOT }, botId: BOT, startedAt: now });
    ledger.charge("r1", 0.03, "m");
    ledger.charge("r1", 0.025, "m");
    ledger.charge("r1", null);
    expect(ledger.run("r1")).toMatchObject({ credits: 5.5, turns: 3, models: ["m"] });
    expect(ledger.capStatus(BOT, { credits: 5, period: "day" }, now)).toMatchObject({ reached: true, spent: 5.5, ratio: 1, resetsAt: new Date(2026, 5, 16).getTime() });
    expect(ledger.capStatus(BOT, { credits: 6, period: "month" }, now).reached).toBe(false);
    // Yesterday's runs do not count against today's cap.
    expect(ledger.spent(BOT, periodStart("day", now + 86_400_000))).toBe(0);
    expect(periodEnd("total", now)).toBeNull();
    expect(ledger.end("r1", "complete", now + 1000)?.status).toBe("complete");
    expect(ledger.csv(() => "Ada, the bot")).toContain('"Ada, the bot",bot,complete,5.5000,3,m');
    expect(ledger.run("r1")?.byModel).toEqual({ m: 5.5 });
    // A period: only the runs that started inside it, in the list and the CSV.
    ledger.begin({ runId: "r2", conversationId: CONVERSATION, chat: { kind: "bot", id: BOT }, botId: BOT, startedAt: now + 86_400_000 });
    expect(ledger.between(now + 1, now + 2 * 86_400_000).map((run) => run.runId)).toEqual(["r2"]);
    expect(ledger.csv(() => "Ada", now + 1).split("\n").filter(Boolean)).toHaveLength(2);
    const reloaded = new SpendLedger();
    reloaded.load(JSON.parse(JSON.stringify(ledger.data())));
    expect(reloaded.spent(null, 0)).toBe(5.5);
    expect(normalizedSettings({ capStops: "unattended" }).capStops).toBe("unattended");
    expect(normalizedSettings({ capStops: "sometimes" }).capStops).toBe("everything");
  });
});

describe("links", () => {
  it("reads bot, channel, thread and settings links and nothing else", () => {
    expect(parseCrewLink(`exp-crew://bot/${BOT}`)).toEqual({ kind: "bot", id: BOT });
    expect(parseCrewLink(`EXP-CREW://channel/${CHANNEL.toUpperCase()}`)).toEqual({ kind: "channel", id: CHANNEL });
    expect(parseCrewLink(`exp-crew://thread/${CONVERSATION}?owner=${BOT}`)).toEqual({ kind: "thread", conversationId: CONVERSATION, owner: BOT });
    expect(parseCrewLink("exp-crew://settings/notifications")).toEqual({ kind: "settings", section: "notifications" });
    for (const bad of ["exp-crew://bot/nope", "https://example.com", `exp-crew://bot/${BOT}/send`, "exp-crew://send?text=hi", `exp-crew://thread/${CONVERSATION}?owner=x`]) expect(parseCrewLink(bad)).toBeNull();
    expect(linkFor({ kind: "bot", id: BOT })).toBe(`exp-crew://bot/${BOT}`);
  });
  it("reads install and app links strictly and refuses unsafe install addresses", () => {
    const file = "https://example.com/teams/launch.crew.md";
    expect(parseCrewLink(`exp-crew://install?url=${encodeURIComponent(file)}`)).toEqual({ kind: "install", url: file });
    expect(parseCrewLink(`exp-crew://install?url=${encodeURIComponent(`${file}#x`)}`)).toEqual({ kind: "install", url: file });
    expect(parseCrewLink("exp-crew://install?template=launch-team")).toEqual({ kind: "install", template: "launch-team" });
    for (const unsafe of ["http://example.com/a.md", "https://user:pw@example.com/a.md", "https://127.0.0.1/a.md", "https://0x7f.1/a.md", "https://[::1]/a.md",
      "https://localhost/a.md", "https://printer.local/a.md", "https://example.com:8443/a.md", "file:///etc/passwd", "javascript:alert(1)", "https://intranet/a.md"]) {
      expect(checkedInstallUrl(unsafe)).toBeNull();
      expect(parseCrewLink(`exp-crew://install?url=${encodeURIComponent(unsafe)}`)).toEqual({ kind: "install", refused: true });
    }
    expect(checkedInstallUrl(`https://example.com/${"a".repeat(2001)}`)).toBeNull();
    // One parameter only: a link cannot name a file and a template, or carry anything else.
    expect(parseCrewLink(`exp-crew://install?url=${encodeURIComponent(file)}&apply=1`)).toEqual({ kind: "install", refused: true });
    expect(parseCrewLink("exp-crew://install?template=../x")).toEqual({ kind: "install", refused: true });
    expect(parseCrewLink("exp-crew://install/now?template=x")).toBeNull();
    expect(parseCrewLink("exp-crew://app/0123456789ABCDEF")).toEqual({ kind: "app", id: "0123456789abcdef" });
    for (const bad of ["exp-crew://app/../x", "exp-crew://app/123", "exp-crew://app/0123456789abcdef/run"]) expect(parseCrewLink(bad)).toBeNull();
    expect(resolveCrewLink({ kind: "install", url: file }, roster())).toEqual({ install: { url: file } });
    expect(resolveCrewLink({ kind: "install", template: "launch-team" }, roster())).toEqual({ install: { template: "launch-team" } });
    expect(resolveCrewLink({ kind: "install", refused: true }, roster())).toEqual({ problem: "link.installRefused" });
    expect(resolveCrewLink({ kind: "app", id: "0123456789abcdef" }, roster())).toEqual({ app: "0123456789abcdef" });
  });
  it("opens only what exists and checks a thread's owner strictly", () => {
    expect(resolveCrewLink({ kind: "bot", id: BOT }, roster())).toEqual({ open: { kind: "bot", id: BOT } });
    expect(resolveCrewLink({ kind: "bot", id: CHANNEL }, roster())).toEqual({ problem: "link.botGone" });
    expect(resolveCrewLink({ kind: "thread", conversationId: CONVERSATION }, roster())).toEqual({ open: { kind: "bot", id: BOT } });
    expect(resolveCrewLink({ kind: "thread", conversationId: CONVERSATION, owner: CHANNEL }, roster())).toEqual({ problem: "link.threadGone", fallback: { kind: "channel", id: CHANNEL } });
    // A bot's own thread opens that thread.
    const THREAD = "55555555-5555-4555-8555-555555555555";
    const withThread = roster();
    withThread.bots[0]!.threads = [THREAD];
    expect(resolveCrewLink({ kind: "thread", conversationId: THREAD, owner: BOT }, withThread)).toEqual({ open: { kind: "bot", id: BOT, thread: THREAD } });
  });
  it("opens a bot's or a channel's thread itself, and still refuses another owner's thread (E-066)", () => {
    const THREAD = "55555555-5555-4555-8555-555555555555", ROOM_THREAD = "66666666-6666-4666-8666-666666666666";
    const crew = roster();
    crew.bots[0]!.threads = [THREAD];
    expect(resolveCrewLink({ kind: "thread", conversationId: THREAD, owner: BOT }, crew)).toEqual({ open: { kind: "bot", id: BOT, thread: THREAD } });
    expect(resolveCrewLink({ kind: "thread", conversationId: THREAD, owner: CHANNEL }, crew)).toEqual({ problem: "link.threadGone", fallback: { kind: "channel", id: CHANNEL } });
    // A channel's threads are known to the app's lookup, not the roster.
    const chatFor = (id: string) => id === ROOM_THREAD ? { kind: "channel" as const, id: CHANNEL, thread: ROOM_THREAD } : rosterChatFor(crew, id);
    expect(resolveCrewLink({ kind: "thread", conversationId: ROOM_THREAD, owner: CHANNEL }, crew, chatFor)).toEqual({ open: { kind: "channel", id: CHANNEL, thread: ROOM_THREAD } });
    expect(resolveCrewLink({ kind: "thread", conversationId: ROOM_THREAD }, crew)).toEqual({ problem: "link.threadGone" });
  });
});

describe("notifications", () => {
  const setup = (overrides: Partial<NotifierDeps> = {}) => {
    const shown: Array<{ title: string; closed: boolean; click: () => void }> = [];
    const opened: unknown[] = [];
    const settings = defaultSettings();
    const notifier = new CrewNotifier({
      settings: () => settings, rule: () => "all", visible: () => false,
      show: (banner, click) => { const entry = { title: banner.title, closed: false, click }; shown.push(entry); return { close: () => { entry.closed = true; } }; },
      open: (chat) => opened.push(chat), changed: () => {}, ...overrides,
    });
    return { notifier, shown, opened, settings };
  };
  it("raises one banner per bot, replacing the older one, and a click opens the chat", () => {
    const { notifier, shown, opened } = setup();
    notifier.notify({ kind: "done", chat: { kind: "bot", id: BOT }, title: "Ada", body: "First" });
    notifier.notify({ kind: "done", chat: { kind: "bot", id: BOT }, title: "Ada", body: "Second" });
    expect(shown.map((entry) => entry.closed)).toEqual([true, false]);
    shown[1]!.click();
    expect(opened).toEqual([{ kind: "bot", id: BOT }]);
    expect(notifier.unreadCount()).toBe(0);
  });
  it("stays quiet for the open chat, empty replies, a bot's off rule and disabled kinds", () => {
    expect(setup({ visible: () => true }).notifier.notify({ kind: "done", chat: { kind: "bot", id: BOT }, title: "Ada", body: "Hi" })?.shown).toBe(false);
    expect(setup().notifier.notify({ kind: "done", chat: { kind: "bot", id: BOT }, title: "Ada", body: "  " })).toBeNull();
    expect(setup({ rule: () => "off" }).notifier.notify({ kind: "needs-you", chat: { kind: "bot", id: BOT }, title: "Ada", body: "?" })).toBeNull();
    const needsYouOnly = setup({ rule: () => "needs-you" });
    expect(needsYouOnly.notifier.notify({ kind: "done", chat: { kind: "bot", id: BOT }, title: "Ada", body: "Hi" })?.shown).toBe(false);
    expect(needsYouOnly.notifier.notify({ kind: "needs-you", chat: { kind: "bot", id: BOT }, title: "Ada", body: "?" })?.shown).toBe(true);
    const off = setup();
    off.settings.notifications.done = false;
    expect(off.notifier.notify({ kind: "done", chat: { kind: "bot", id: BOT }, title: "Ada", body: "Hi" })?.shown).toBe(false);
    // A spend cap shows even in the open chat: it stops work.
    expect(setup({ visible: () => true }).notifier.notify({ kind: "spend", chat: { kind: "bot", id: BOT }, title: "Cap", body: "5" })?.shown).toBe(true);
  });
});

describe("tray, power and diagnostics", () => {
  const t = (key: string, vars?: Record<string, string | number>) => vars ? `${key}:${JSON.stringify(vars)}` : key;
  it("lists working and unread chats once and offers the switches", () => {
    const chat = { kind: "bot" as const, id: BOT };
    const model: TrayModel = { working: [{ chat, name: "Ada" }], unread: [{ chat, name: "Ada" }], needsYou: 0, pausedAll: false, keepAwake: true, openAtLogin: false, loginSupported: false };
    const items = trayMenu(model, t);
    expect(items.filter((item) => item.type !== "separator" && item.action?.kind === "chat")).toHaveLength(1);
    expect(items.some((item) => item.type !== "separator" && item.action?.kind === "open-at-login")).toBe(false);
    expect(items.find((item) => item.type !== "separator" && item.action?.kind === "pause-all")).toMatchObject({ label: "tray.pauseAll", action: { paused: true } });
    // Stop all work shows only while something runs.
    expect(items.some((item) => item.type !== "separator" && item.action?.kind === "stop-all")).toBe(items.some((item) => item.type === "normal" && item.label.startsWith("tray.rowWorking")));
  });
  it("keeps awake only while working, and on battery only when allowed", () => {
    const hold = vi.fn();
    const awake = new KeepAwake(hold);
    expect(awake.update({ working: 1, enabled: true, onBattery: false, allowOnBattery: false })).toBe(true);
    expect(awake.update({ working: 1, enabled: true, onBattery: true, allowOnBattery: false })).toBe(false);
    expect(awake.update({ working: 0, enabled: true, onBattery: false, allowOnBattery: false })).toBe(false);
    expect(hold.mock.calls).toEqual([[true], [false]]);
  });
  it("keeps keys, message text and the person's name out of a diagnostics bundle", () => {
    expect(scrub("key xpl_abcdefghijkl and /Users/sam/x", "/Users/sam")).toBe("key [secret removed] and ~/x");
    const log = new ShellLog();
    log.add("error", "app", "Bearer abcdefghijklmnop failed");
    const settings = { ...defaultSettings(), userName: "Sam" };
    const text = JSON.stringify(diagnosticsBundle({ app: { version: "1", electron: "1", chrome: "1", node: "1", platform: "x", locale: "en" }, settings, roster: roster(), runs: [],
      slots: { active: 0, queued: 0, limit: 6 }, held: 0, secrets: 2, log: log.list(), power: { keepingAwake: false, onBattery: false } }));
    for (const hidden of ["Sam", "Ada", "secret persona", "hush instructions", "abcdefghijklmnop"]) expect(text).not.toContain(hidden);
    // An entry saved before the wider list still leaves scrubbed.
    const old = { at: 1, level: "error" as const, source: "app", message: "AKIAABCDEFGHIJKLMNOP and glpat-abcdefghijklmnopqrstu" };
    const exported = JSON.stringify(diagnosticsBundle({ app: { version: "1", electron: "1", chrome: "1", node: "1", platform: "x", locale: "en" }, settings, roster: roster(), runs: [],
      slots: { active: 0, queued: 0, limit: 6 }, held: 0, secrets: 0, log: [old], power: { keepingAwake: false, onBattery: false } }));
    expect(exported).not.toMatch(/AKIAABCDEFGHIJKLMNOP|glpat-/);
    expect(text).toContain('"userNameSet":true');
  });
});

describe("vault", () => {
  let root = "";
  afterEach(async () => { if (root) await rm(root, { recursive: true, force: true }); });
  const encryption = { available: async () => true, encrypt: async (value: string) => Buffer.from(`sealed:${value}`), decrypt: async (value: Buffer) => value.toString().replace(/^sealed:/, "") };
  it("keeps values sealed on disk, lists names only and limits who may use each", async () => {
    root = await mkdtemp(join(tmpdir(), "crew-vault-"));
    const vault = new SecretVault(join(root, "shell", "vault.json"), encryption);
    await vault.save({ name: "GITHUB_TOKEN", value: "ghp_supersecretvalue", description: "GitHub", bots: [BOT] });
    expect(await vault.list()).toEqual([expect.objectContaining({ name: "GITHUB_TOKEN", bots: [BOT] })]);
    expect(JSON.stringify(await vault.list())).not.toContain("supersecret");
    expect(await readFile(join(root, "shell", "vault.json"), "utf8")).not.toContain("ghp_supersecretvalue");
    await expect(vault.valuesFor(CHANNEL, ["GITHUB_TOKEN"])).rejects.toThrow(/no secret named/);
    expect(await vault.valuesFor(BOT, ["GITHUB_TOKEN"])).toEqual([{ name: "GITHUB_TOKEN", value: "ghp_supersecretvalue" }]);
    await vault.save({ name: "GITHUB_TOKEN", description: "GitHub, read-only" });
    expect(await vault.valuesFor(BOT, ["GITHUB_TOKEN"])).toEqual([{ name: "GITHUB_TOKEN", value: "ghp_supersecretvalue" }]);
    expect(await vault.importEnv("# comment\nexport api_key=\"a\\nb\"\nPLAIN=value # note\nbad line\n")).toBe(2);
    const reopened = new SecretVault(join(root, "shell", "vault.json"), encryption);
    expect((await reopened.list()).map((entry) => entry.name)).toEqual(["API_KEY", "GITHUB_TOKEN", "PLAIN"]);
    await expect(vault.save({ name: "lower" , value: "x" })).rejects.toThrow(/capital letters/);
    await vault.forgetBot(BOT);
    expect((await vault.list()).find((entry) => entry.name === "GITHUB_TOKEN")?.bots).toEqual([]);
  });
  it("parses .env files and hides values in output", () => {
    expect(parseEnv("A=1\n'x'=2\nB='two words'")).toEqual([{ name: "A", value: "1" }, { name: "B", value: "two words" }]);
    expect(redact("token abcd and abcdef", [{ name: "SHORT", value: "abcd" }, { name: "LONG", value: "abcdef" }])).toBe("token [SHORT] and [LONG]");
  });
  it("runs a command with secrets in its environment and their values hidden", async () => {
    root = await mkdtemp(join(tmpdir(), "crew-run-"));
    const output = await runWithSecrets("echo $TOKEN; echo $HOME_SECRET_ABSENT; pwd", root, [{ name: "TOKEN", value: "s3cr3t-value" }], new AbortController().signal, { PATH: process.env.PATH, OTHER_SECRET: "leak" });
    expect(output).toContain("[TOKEN]");
    expect(output).not.toContain("s3cr3t-value");
    expect(output).toContain("[exit 0]");
    await expect(runWithSecrets("echo $OTHER_SECRET", root, [], new AbortController().signal, { PATH: process.env.PATH, OTHER_SECRET: "leak" })).resolves.not.toContain("leak");
    await expect(runWithSecrets("sleep 5", root, [], new AbortController().signal, { PATH: process.env.PATH }, 100)).rejects.toThrow(/longer than/);
  });
});
