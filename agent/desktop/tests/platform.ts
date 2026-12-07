import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { expect, type ElectronApplication } from "@playwright/test";
import type { PlatformAccount } from "../src/shared.js";

export const testAccount: PlatformAccount = { userId: "alice", sessionId: "alice-session", email: "alice@example.test", organization: { id: "lab", name: "Lab" } };

export async function hostedPage(app: ElectronApplication, origin: string) {
  const find = () => app.context().pages().find((page) => page.url().startsWith(origin + "/"));
  await expect.poll(() => !!find()).toBe(true);
  return find()!;
}

/** Browser pages, cookie changes, and the desktop HTTP contract, on a fresh loopback origin per test. */
export async function startTestPlatform(initial: "alice" | null = "alice") {
  const grants: string[] = [];
  const revoked: string[] = [];
  const requests: { path: string; hasAuthorization: boolean }[] = [];
  const server = createServer(async (req, res) => {
    const path = new URL(req.url!, "http://localhost").pathname;
    const cookies = new Map((req.headers.cookie ?? "").split("; ").map((part) => part.split("=") as [string, string]));
    const member = cookies.get("member") ?? initial;
    const user = member === "alice" || member === "bob" ? member : null;
    const org = cookies.get("org") === "studio" ? "studio" : "lab";
    const account = user ? { ...testAccount, userId: user, sessionId: user + "-session", email: user + "@example.test",
      organization: { id: org, name: org === "lab" ? "Lab" : "Studio" } } : null;
    requests.push({ path, hasAuthorization: !!req.headers.authorization });
    const json = (body: unknown, status = 200) => { res.writeHead(status, { "content-type": "application/json", "cache-control": "no-store" }); res.end(JSON.stringify(body)); };
    const change = (key: string, value: string) => res.setHeader("set-cookie", key + "=" + value + "; Path=/; HttpOnly; SameSite=Lax; Max-Age=86400");
    if (path === "/api/desktop/session") {
      if (req.method === "GET") { json(account, account ? 200 : 401); return; }
      if (req.headers["x-exp-code-desktop"] !== "1" ||
          (req.headers.origin && req.headers.origin !== "http://" + req.headers.host)) { json({}, 403); return; }
      if (req.method === "DELETE") { change("member", "out"); json({ ok: true }); return; }
      if (req.method === "POST") {
        const chunks: Buffer[] = [];
        for await (const chunk of req) chunks.push(chunk);
        const expected = JSON.parse(Buffer.concat(chunks).toString());
        if (!account || expected.userId !== account.userId || expected.orgId !== org || expected.sessionId !== account.sessionId) { json({}, 409); return; }
        const id = "key-" + (grants.length + 1);
        grants.push(id);
        json({ secret: "xpl_fixture_" + user + "_" + id, apiKey: { id } }); return;
      }
    }
    if (path.startsWith("/api/keys/") && req.method === "DELETE") { revoked.push(path.split("/").at(-1)!); json({ ok: true }); return; }
    if (path.startsWith("/test/")) {
      const action = path.split("/").at(-1)!;
      if (action === "studio") change("org", "studio"); else change("member", action);
      res.writeHead(303, { location: "/usage" }); res.end(); return;
    }
    res.writeHead(200, { "content-type": "text/html", "cache-control": "no-store" });
    res.end(`<!doctype html><title>Experiential test platform</title><h1>${path}</h1>
      <p id="account">${account ? account.email + " " + account.organization.name : "Signed out"}</p>
      <a href="/test/alice">Sign in as Alice</a> <a href="/test/bob">Sign in as Bob</a>
      <a href="/test/out">Sign out on website</a> <a href="/test/studio">Switch organization</a>
      <a href="/models">Models</a> <a href="/chat">Chat</a>
      <button onclick="history.pushState({}, '', '/chat?model=fake-model')">Open Chat in page</button>`);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { origin: "http://127.0.0.1:" + (server.address() as AddressInfo).port, grants, revoked, requests,
    close: () => { server.closeAllConnections(); return new Promise<void>((resolve) => server.close(() => resolve())); } };
}
