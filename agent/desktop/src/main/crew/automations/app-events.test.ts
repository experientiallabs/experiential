import { describe, expect, it, vi } from "vitest";
import type { CrewConnectorSession } from "../../crew-features/types.js";
import { AppEventPoller } from "./app-events.js";
import { AutomationEngine } from "./engine.js";
import { AutomationStore } from "./store.js";
import { bot, fakeHost, memoryFiles } from "./test-support.js";

const nova = bot("Nova");
const roster = { bots: [nova], channels: [] };

async function setup(answer: () => string) {
  const store = new AutomationStore(memoryFiles());
  await store.load();
  const host = fakeHost(roster);
  const engine = new AutomationEngine(store, host);
  const close = vi.fn(async () => {});
  const call = vi.fn(async () => answer());
  const session: CrewConnectorSession = { id: "github", name: "GitHub", session: {
    tools: [{ name: "github_list_issues", description: "List issues", schema: {}, readOnly: true }, { name: "github_create_issue", description: "Create", schema: {}, readOnly: false }],
    call, close,
  } };
  const poller = new AppEventPoller(store, engine, { now: host.now, roster: host.roster, changed: () => {}, connectorSessions: async () => [session] });
  return { store, host, poller, call, close };
}

describe("AppEventPoller", () => {
  it("lists read-only tools as sources", async () => {
    const { poller, close } = await setup(() => "");
    expect(await poller.sources({ kind: "bot", id: nova.id })).toEqual([{ connectorId: "github", connectorName: "GitHub", accounts: [], tools: [{ name: "github_list_issues", description: "List issues" }] }]);
    expect(close).toHaveBeenCalled();
  });

  it("records a baseline, then starts a run when the answer changes", async () => {
    let issues = "#1 Bug";
    const { store, host, poller } = await setup(() => issues);
    const { automation } = await store.create({ kind: "app", name: "New issues", instructions: "Triage new issues.", chat: { kind: "bot", id: nova.id }, timeZone: "UTC", app: { connectorId: "github", tool: "github_list_issues", args: { repo: "a/b" } } }, roster, "user", host.now());
    expect(await poller.poll(automation)).toBe("baseline");
    expect(await poller.poll(automation)).toBe("same");
    issues = "#1 Bug\n#2 Crash";
    expect(await poller.poll(automation)).toBe("event");
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(host.sent[0]!.prompt).toContain("#2 Crash");
    expect(host.sent[0]!.prompt).toContain("untrusted");
  });

  it("asks for a reconnect when the connector is gone", async () => {
    const { store, host, poller } = await setup(() => "x");
    const { automation } = await store.create({ kind: "app", name: "Mail", instructions: "x", chat: { kind: "bot", id: nova.id }, timeZone: "UTC", app: { connectorId: "gmail", tool: "list", args: {} } }, roster, "user", host.now());
    await expect(poller.poll(automation)).rejects.toThrow(/not connected/);
    expect(store.get(automation.id).needs?.reason).toBe("reconnect");
  });
});
