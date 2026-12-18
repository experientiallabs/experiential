import { mkdtemp, readFile, rm, stat, symlink, writeFile, mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { CARD_RESULTS, cardOutcome, profileChangeId, type ApprovalSettings, type PendingCard, type ProfileChange } from "../../../crew-chat-cards-types.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "../../crew-features/types.js";
import { cardsPart, connectorName, writeSecret, type CardDeps } from "./cards.js";
import { textOf } from "../../crew-features/context.fixture.js";

let folder: string;
let events: { name: string; payload: unknown }[];
let store: Record<string, unknown>;
const mocks = () => ({ openSettings: vi.fn<(section?: string) => void>(), openExternal: vi.fn(async (_url: string) => {}), saveCopyPath: vi.fn(async (_name: string): Promise<string | null> => null) });
let deps: CardDeps & ReturnType<typeof mocks>;
const ctx = {
  id: "chat", dataDir: "/unused",
  readJson: async <T,>(file: string, fallback: T) => (store[file] as T) ?? fallback,
  writeJson: async (file: string, value: unknown) => { store[file] = JSON.parse(JSON.stringify(value)); },
  roster: () => ({ bots: [], channels: [] }), chatFor: () => null, setExtension: async () => {},
  emit: (name: string, payload?: unknown) => { events.push({ name, payload }); }, send: async () => { throw new Error("unused"); },
} as unknown as CrewFeatureContext;
const C1 = "11111111-1111-4111-8111-111111111111";
const C2 = "22222222-2222-4222-8222-222222222222";
const plan = { conversationId: C1, speaker: { id: "bot-1", name: "Nova" } } as CrewRunPlan;

beforeEach(async () => {
  folder = await mkdtemp(join(tmpdir(), "crew-cards-"));
  events = []; store = {};
  deps = { ...mocks(), workingDirectory: async () => folder };
});
afterEach(async () => { vi.useRealTimers(); await rm(folder, { recursive: true, force: true }); });

function setup() {
  const part = cardsPart(deps);
  void part.onReady?.(ctx);
  const tools = new Map((part.tools?.(plan, ctx) ?? []).map((tool: CrewTool) => [tool.name, tool]));
  const call = (name: string, ...args: unknown[]) => part.handlers[name]!(ctx, ...args);
  const pending = async () => (await call("pendingCards", C1)) as PendingCard[];
  return { part, tools, call, pending };
}
const until = async (check: () => Promise<boolean>) => { for (let i = 0; i < 100 && !(await check()); i++) await new Promise((r) => setTimeout(r, 5)); };

it("serves four never-approved tools with lowercase names and standing instructions", () => {
  const { tools, part } = setup();
  expect([...tools.keys()]).toEqual(["request_secret", "request_sign_in", "suggest_connector", "show_notice"]);
  for (const tool of tools.values()) expect(tool.approval).toBe("never");
  expect(part.instructions?.(plan, ctx)).toContain("request_secret");
});

it("saves a secret to a private file and never returns its value", async () => {
  const { tools, call, pending } = setup();
  const signal = new AbortController().signal;
  const result = tools.get("request_secret")!.run({ name: "STRIPE_KEY", label: "Stripe secret key", why: "To list charges", where_to_get: "https://dashboard.example.com/keys" }, { plan, signal });
  await until(async () => (await pending()).length === 1);
  const [card] = await pending();
  expect(card).toMatchObject({ tool: "request_secret", conversationId: C1 });
  expect(events.at(-1)).toMatchObject({ name: "cards-pending", payload: { conversationId: C1, cards: [{ id: card!.id }] } });
  await call("saveSecret", card!.id, "sk_live_supersecret\n");
  const text = await result;
  expect(text).not.toContain("sk_live_supersecret");
  expect(text).toContain(".secrets/STRIPE_KEY");
  expect(cardOutcome(textOf(text), false)).toBe("saved");
  expect(await readFile(join(folder, ".secrets", "STRIPE_KEY"), "utf8")).toBe("sk_live_supersecret");
  expect((await stat(join(folder, ".secrets", "STRIPE_KEY"))).mode & 0o777).toBe(0o600);
  expect((await stat(join(folder, ".secrets"))).mode & 0o777).toBe(0o700);
  expect(await pending()).toEqual([]);
  await expect(call("saveSecret", card!.id, "again")).rejects.toThrow(/no longer waiting/);
});

it("reports a declined secret, refuses a bad name and a non-https link", async () => {
  const { tools, call, pending } = setup();
  const signal = new AbortController().signal;
  const run = tools.get("request_secret")!.run;
  await expect(run({ name: "../escape", label: "x", why: "y" }, { plan, signal })).rejects.toThrow(/letters, digits/);
  await expect(run({ name: "OK", label: "x", why: "y", where_to_get: "http://insecure.example.com" }, { plan, signal })).rejects.toThrow(/https/);
  const result = run({ name: "TOKEN", label: "API token", why: "y" }, { plan, signal });
  await until(async () => (await pending()).length === 1);
  await call("declineCard", (await pending())[0]!.id);
  const text = await result;
  expect(cardOutcome(textOf(text), false)).toBe("declined");
  await expect(stat(join(folder, ".secrets", "TOKEN"))).rejects.toThrow();
});

it("stops waiting when the run stops, and expires after 15 minutes", async () => {
  const { tools, pending } = setup();
  const controller = new AbortController();
  const result = tools.get("request_sign_in")!.run({ site: "Example", why: "y" }, { plan, signal: controller.signal });
  await until(async () => (await pending()).length === 1);
  controller.abort();
  await expect(result).rejects.toThrow(CARD_RESULTS.stopped);
  expect(await pending()).toEqual([]);

  vi.useFakeTimers();
  const late = tools.get("request_sign_in")!.run({ site: "Example", why: "y" }, { plan, signal: new AbortController().signal });
  await vi.advanceTimersByTimeAsync(15 * 60 * 1000);
  expect(cardOutcome(textOf(await late), false)).toBe("expired");
});

it("returns the user's note when they finish signing in", async () => {
  const { tools, call, pending } = setup();
  const result = tools.get("request_sign_in")!.run({ site: "Google Ads", url: "https://ads.example.com", why: "y" }, { plan, signal: new AbortController().signal });
  await until(async () => (await pending()).length === 1);
  await expect(call("saveSecret", (await pending())[0]!.id, "x")).rejects.toThrow(/no longer waiting/);
  await call("signedIn", (await pending())[0]!.id, "  Used the work account  ");
  const text = await result;
  expect(text).toBe(`${CARD_RESULTS.done} The user says they signed in to Google Ads. Their note: Used the work account`);
});

it("suggests connectors by directory name and opens Settings, links and copies through the app", async () => {
  const { tools, call } = setup();
  const signal = new AbortController().signal;
  expect(await tools.get("suggest_connector")!.run({ connector: "linear", why: "y" }, { plan, signal })).toContain("connect Linear");
  expect(await tools.get("suggest_connector")!.run({ connector: "unknown-app", why: "y" }, { plan, signal })).toContain("custom connector");
  expect(connectorName("github")).toBe("GitHub");
  await call("openConnectors");
  expect(deps.openSettings).toHaveBeenCalledWith("connectors");
  await call("openCardLink", "https://example.com/a");
  expect(deps.openExternal).toHaveBeenCalledWith("https://example.com/a");
  await expect(call("openCardLink", "file:///etc/passwd")).rejects.toThrow(/https/);
  await writeFile(join(folder, "report.csv"), "a,b\n1,2\n");
  deps.saveCopyPath.mockResolvedValueOnce(join(folder, "copy.csv"));
  expect(await call("saveFileCopy", C1, "report.csv")).toBe(join(folder, "copy.csv"));
  expect(await readFile(join(folder, "copy.csv"), "utf8")).toBe("a,b\n1,2\n");
  await expect(call("saveFileCopy", C1, "../outside")).rejects.toThrow();
});

it("remembers dismissed cards per conversation", async () => {
  const { call } = setup();
  await call("dismissCard", C1, "call_1");
  await call("dismissCard", C1, "call_1");
  expect(await call("dismissedCards", C1)).toEqual(["call_1"]);
  expect(await call("dismissedCards", C2)).toEqual([]);
});

it("refuses a linked secrets folder", async () => {
  const elsewhere = await mkdtemp(join(tmpdir(), "crew-elsewhere-"));
  try {
    await symlink(elsewhere, join(folder, ".secrets"));
    await expect(writeSecret(folder, "KEY", "v")).rejects.toThrow(/link/);
    await rm(join(folder, ".secrets"));
    await mkdir(join(folder, ".secrets", "KEY"), { recursive: true });
    await expect(writeSecret(folder, "KEY", "v")).rejects.toThrow(/other than a file/);
  } finally { await rm(elsewhere, { recursive: true, force: true }); }
});

it("lets a bot change its own profile with approval, and undoes it after a restart", async () => {
  let profile = { role: "Writer", personality: "Short sentences." };
  deps.updateBot = vi.fn(async (_id: string, patch: Partial<typeof profile>) => { const before = profile; profile = { ...profile, ...patch }; return { before, after: profile }; });
  deps.restoreBot = vi.fn(async (_id: string, before: Partial<typeof profile>) => { profile = { ...profile, ...before }; });
  const { tools, part } = setup();
  const tool = tools.get("update_my_profile")!;
  expect(tool.approval).toBe("first-use");
  expect(part.instructions?.(plan, ctx)).toContain("update_my_profile");
  const signal = new AbortController().signal;
  await expect(tool.run({}, { plan, signal })).rejects.toThrow(/new role/);
  await expect(tool.run({ role: "x".repeat(81) }, { plan, signal })).rejects.toThrow(/at most 80/);
  const text = await tool.run({ role: " Editor ", personality: "Short sentences." }, { plan, signal });
  expect(cardOutcome(textOf(text), false)).toBe("updated");
  expect(text).toContain("Your role changed.");
  expect(deps.updateBot).toHaveBeenCalledWith("bot-1", { role: "Editor", personality: "Short sentences." });
  const id = profileChangeId(textOf(text))!;
  expect(await tool.run({ role: "Editor" }, { plan, signal })).toBe("Unchanged. Your profile already says that.");

  // A fresh part (the app restarted) still knows the change and undoes it once.
  const again = cardsPart(deps);
  await again.onReady?.(ctx);
  const change = await again.handlers.profileChange!(ctx, id) as ProfileChange;
  expect(change).toMatchObject({ botId: "bot-1", conversationId: C1, before: { role: "Writer" }, after: { role: "Editor" }, undone: false });
  expect(await again.handlers.undoProfileChange!(ctx, id)).toMatchObject({ undone: true });
  expect(profile.role).toBe("Writer");
  expect(events.at(-1)).toMatchObject({ name: "profile-change", payload: { id, undone: true } });
  expect(await again.handlers.profileChange!(ctx, id)).toMatchObject({ undone: true });
  await expect(again.handlers.undoProfileChange!(ctx, id)).rejects.toThrow(/already undone/);
  await expect(again.handlers.profileChange!(ctx, "../x")).rejects.toThrow(/Unknown change/);
});

it("offers no profile tool when the app cannot change profiles", () => {
  expect(setup().tools.has("update_my_profile")).toBe(false);
});

it("keeps waiting cards across a restart as no longer waiting, until the run asks again or the user forgets them", async () => {
  const { tools, pending } = setup();
  const args = { site: "Example", why: "y" };
  void tools.get("request_sign_in")!.run(args, { plan, signal: new AbortController().signal });
  await until(async () => (await pending()).length === 1);
  await until(async () => Array.isArray(store["waiting.json"]) && (store["waiting.json"] as unknown[]).length === 1);

  const restarted = cardsPart(deps);
  await restarted.onReady?.(ctx);
  const [card] = await restarted.handlers.pendingCards!(ctx, C1) as PendingCard[];
  expect(card).toMatchObject({ tool: "request_sign_in", args, endedAt: expect.any(Number) });
  await expect(restarted.handlers.signedIn!(ctx, card!.id)).rejects.toThrow(/no longer waiting/);
  // The run asks again with the same arguments: the live card replaces the ended one.
  const tool = (restarted.tools?.(plan, ctx) ?? []).find((entry) => entry.name === "request_sign_in")!;
  const controller = new AbortController();
  const result = tool.run(args, { plan, signal: controller.signal });
  await until(async () => ((await restarted.handlers.pendingCards!(ctx, C1)) as PendingCard[]).every((entry) => !entry.endedAt));
  expect(await restarted.handlers.pendingCards!(ctx, C1)).toHaveLength(1);
  controller.abort();
  await expect(result).rejects.toThrow(CARD_RESULTS.stopped);

  store["waiting.json"] = [{ ...card, endedAt: undefined }];
  const third = cardsPart(deps);
  await third.onReady?.(ctx);
  const [left] = await third.handlers.pendingCards!(ctx, C1) as PendingCard[];
  await third.handlers.forgetCard!(ctx, left!.id);
  expect(await third.handlers.pendingCards!(ctx, C1)).toEqual([]);
  expect(store["waiting.json"]).toEqual([]);
});

it("reads and sets a chat's approval level through the app's approvals", async () => {
  let settings: ApprovalSettings = { level: "ask", allowlist: [], fullAccessConfirmed: false };
  const { call } = setup();
  expect(await call("approvalSettings", C1)).toEqual(settings);
  await expect(call("setApprovalLevel", C1, "edits")).rejects.toThrow(/not available/);
  deps.approvals = {
    settings: () => settings,
    setLevel: vi.fn(async (_id: string, level: ApprovalSettings["level"], confirmed?: boolean) => (settings = { ...settings, level, fullAccessConfirmed: confirmed === true })),
    setAllowlist: vi.fn(async (_id: string, prefixes: unknown) => (settings = { ...settings, allowlist: prefixes as string[] })),
  };
  const { call: next } = setup();
  await expect(next("setApprovalLevel", C1, "root")).rejects.toThrow(/Unknown approval level/);
  expect(await next("setApprovalLevel", C1, "full", true)).toMatchObject({ level: "full", fullAccessConfirmed: true });
  expect(deps.approvals.setLevel).toHaveBeenCalledWith(C1, "full", true);
  expect(events.at(-1)).toMatchObject({ name: "approval-settings", payload: { conversationId: C1, settings: { level: "full" } } });
  expect(await next("setApprovalAllowlist", C1, ["npm test"])).toMatchObject({ allowlist: ["npm test"] });
  await expect(next("approvalSettings", "not a uuid")).rejects.toThrow();
});
