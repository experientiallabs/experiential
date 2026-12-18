import { afterEach, describe, expect, it, vi } from "vitest";
import type { ConnectorSession } from "../connector-tools.js";
import { ChatApps, configureChatApps } from "./local-apps-mcp.js";
import { LocalAppServer } from "./local-apps-serve.js";

const selection = { id: "custom-abc", connectionId: "conn-1" };
function session(): ConnectorSession & { calls: string[] } {
  const calls: string[] = [];
  return {
    calls,
    tools: [
      { name: "mcp__custom_abc__chart", description: "Chart", schema: {}, readOnly: true },
      { name: "mcp__custom_abc__read_rows", description: "Rows", schema: {}, readOnly: true },
      { name: "mcp__custom_abc__delete_rows", description: "Delete", schema: {}, readOnly: false },
    ],
    appResource: (name) => name === "mcp__custom_abc__chart" ? "ui://chart/app" : undefined,
    readResource: async (uri) => `<p>${uri}</p>`,
    call: async (name) => { calls.push(name); return { text: `ran ${name}` }; },
    close: async () => {},
  };
}

afterEach(() => configureChatApps(null));

describe("ChatApps", () => {
  it("shows a tool's app only when its connector's switch is on, and reads it once", async () => {
    const open = session();
    const sessions = vi.fn(async () => [open]);
    let on = false;
    configureChatApps({ sessions, showsApps: async () => on });
    const server = new LocalAppServer();
    const apps = new ChatApps(server, () => [selection]);
    expect(await apps.find("c1", "mcp__custom_abc__chart")).toBeNull();
    on = true;
    const fresh = new ChatApps(server, () => [selection]);
    expect(await fresh.find("c1", "bash")).toBeNull();
    expect(await fresh.find("c1", "mcp__custom_abc__read_rows")).toBeNull();
    const app = await fresh.find("c1", "mcp__custom_abc__chart");
    expect(app?.url).toMatch(/^crew-app:\/\/mcp-[0-9a-f]{16}\/index\.html$/);
    expect(await (await server.respond(app!.url)).text()).toBe("<p>ui://chart/app</p>");
    await fresh.find("c1", "mcp__custom_abc__chart");
    expect(sessions).toHaveBeenCalledTimes(2);
  });
  it("lets an app call only its server's read-only tools", async () => {
    const open = session();
    configureChatApps({ sessions: async () => [open], showsApps: async () => true });
    const apps = new ChatApps(new LocalAppServer(), () => [selection]);
    const app = await apps.find("c1", "mcp__custom_abc__chart");
    expect(await apps.call(app!.host, "read_rows", { limit: 2 })).toBe("ran mcp__custom_abc__read_rows");
    await expect(apps.call(app!.host, "delete_rows", {})).rejects.toThrow("only the bot may call it");
    await expect(apps.call(app!.host, "nope", {})).rejects.toThrow("not one of this connector's tools");
    await expect(apps.call("mcp-0000000000000000", "read_rows", {})).rejects.toThrow("no longer connected");
    expect(open.calls).toEqual(["mcp__custom_abc__read_rows"]);
  });
});
