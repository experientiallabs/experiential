import { describe, expect, it } from "vitest";
import type { CrewBot } from "../../shared.js";
import { routeBody, routeMessage, verdict } from "./routing.js";

const bot = (id: string, name: string) => ({ id, name, role: "Role", personality: "", model: "m" }) as CrewBot;
const members = [bot("1", "Ada"), bot("2", "Ben")];
const sse = (text: string) => new Response(`data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\ndata: [DONE]\n\n`, { status: 200 });

describe("routing", () => {
  it("uses an answer at or above 0.6 and falls back below it or when malformed", () => {
    expect(verdict('{"choice":"ben","probability":0.9}', members)).toEqual({ kind: "member", botId: "2", probability: 0.9 });
    expect(verdict('{"choice":"ben","probability":0.4}', members)).toMatchObject({ kind: "fallback", reason: "low_confidence" });
    expect(verdict('{"choice":"zed","probability":0.9}', members)).toMatchObject({ kind: "fallback", reason: "unknown" });
    expect(verdict("no idea", members)).toMatchObject({ kind: "fallback", reason: "malformed" });
    expect(verdict('{"choice":"__everyone__","probability":0.7}', members)).toEqual({ kind: "everyone", probability: 0.7 });
  });
  it("sends the routing model the options, recent lines and message, with the user's key", async () => {
    let sent: RequestInit | undefined, url = "";
    const result = await routeMessage({ gateway: { baseUrl: "http://g/v1/", apiKey: "k" }, model: "experiential-small", channelName: "Room", members, recent: ["User: hi"], message: "write it",
      fetch: (async (input: string, init: RequestInit) => { url = input; sent = init; return sse('{"choice":"ada","probability":0.8}'); }) as typeof fetch });
    expect(result).toEqual({ kind: "member", botId: "1", probability: 0.8 });
    expect(url).toBe("http://g/v1/chat/completions");
    expect((sent!.headers as Record<string, string>).authorization).toBe("Bearer k");
    const body = JSON.parse(String(sent!.body));
    expect(body.model).toBe("experiential-small");
    expect(body.messages[1].content).toContain("__everyone__");
    expect(routeBody({ model: "m", channelName: "R", members, recent: ["x".repeat(900)], message: "m" }).messages).toBeDefined();
  });
  it("falls back when the router misses its budget", async () => {
    const slow = ((_: string, init: RequestInit) => new Promise((_resolve, reject) => init.signal!.addEventListener("abort", () => reject(new Error("aborted"))))) as typeof fetch;
    expect(await routeMessage({ gateway: { baseUrl: "http://g/v1", apiKey: "k" }, model: "m", channelName: "R", members, recent: [], message: "m", budgetMs: 20, fetch: slow }))
      .toEqual({ kind: "fallback", reason: "timeout" });
  });
});
