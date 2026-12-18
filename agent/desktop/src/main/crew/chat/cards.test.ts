import { mkdtemp, readFile, rm, stat, symlink, writeFile, mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { CARD_RESULTS, cardOutcome, type PendingCard } from "../../../crew-chat-cards-types.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "../../crew-features/types.js";
import { cardsPart, connectorName, writeSecret, type CardDeps } from "./cards.js";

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
const plan = { conversationId: C1 } as CrewRunPlan;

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
  expect(cardOutcome(text, false)).toBe("saved");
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
  expect(cardOutcome(text, false)).toBe("declined");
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
  expect(cardOutcome(await late, false)).toBe("expired");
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
