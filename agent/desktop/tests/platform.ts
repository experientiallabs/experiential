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

export async function localChatPage(app: ElectronApplication) {
  const find = () => app.context().pages().find((page) => page.url() === "exp-code://app/index.html");
  await expect.poll(() => !!find()).toBe(true);
  return find()!;
}

export function localView(app: ElectronApplication) {
  return app.evaluate(({ BrowserWindow }) => {
    const view = BrowserWindow.getAllWindows()[0]!.contentView.children[0]!;
    return { visible: view.getVisible(), bounds: view.getBounds() };
  });
}

/** Browser pages, cookie changes, and the desktop HTTP contract, on a fresh loopback origin per test. */
export async function startTestPlatform(initial: "alice" | null = "alice") {
  const grants: string[] = [];
  const revoked: string[] = [];
  const requests: { path: string; hasAuthorization: boolean; desktopChat: boolean; deviceSignOut: boolean }[] = [];
  const server = createServer(async (req, res) => {
    const path = new URL(req.url!, "http://localhost").pathname;
    const cookies = new Map((req.headers.cookie ?? "").split("; ").map((part) => part.split("=") as [string, string]));
    const member = cookies.get("member") ?? initial;
    const user = member === "alice" || member === "bob" ? member : null;
    const org = cookies.get("org") === "studio" ? "studio" : "lab";
    const account = user ? { ...testAccount, userId: user, sessionId: user + "-session", email: user + "@example.test",
      organization: { id: org, name: org === "lab" ? "Lab" : "Studio" } } : null;
    requests.push({ path, hasAuthorization: !!req.headers.authorization, desktopChat: req.headers["x-exp-code-shell"] === "1", deviceSignOut: req.headers["x-exp-code-desktop"] === "1" && path === "/auth/sign-out" });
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
    if (path === "/auth/sign-out" && req.method === "POST") { change("member", "out"); json({ ok: true }); return; }
    if (path.startsWith("/test/")) {
      const action = path.split("/").at(-1)!;
      if (action === "studio") change("org", "studio"); else change("member", action);
      res.writeHead(303, { location: action === "studio" ? "/usage" : "/chat" }); res.end(); return;
    }
    if (path === "/no-content") { res.writeHead(204); res.end(); return; }
    if (path === "/chat" && !user) {
      res.writeHead(307, { location: "/signin?next=%2Fchat" }); res.end(); return;
    }
    res.writeHead(200, { "content-type": "text/html", "cache-control": "no-store" });
    const outlet = '<div data-exp-code-chat-outlet></div>';
    const chat = req.headers["x-exp-code-shell"] === "1" ? outlet : "<h1>Hosted Chat</h1>";
    const links = (user ? ["Usage", "Chat", "Models"] : ["Models"]).map((label) => {
      const href = "/" + label.toLowerCase();
      return `<a href="${href}" ${path === href ? 'aria-current="page"' : ""}>${label}</a>`;
    }).join("");
    res.end(`<!doctype html><html lang="en"><title>Experiential test platform</title>
      <style>:root{--accent:light-dark(#0070f3,#50e3c2);--danger:#ee0000}*{box-sizing:border-box}body{display:flex;margin:0;height:100vh;font:14px system-ui}aside{width:208px;flex:none;padding:12px}body.collapsed aside{width:96px}nav a,aside button{display:block;margin-bottom:12px}main{flex:1;min-width:0;padding:20px 24px;display:flex;flex-direction:column}[data-exp-code-chat-outlet]{flex:1;min-height:0}[data-exp-code-overlay]{position:absolute;left:58px;top:80px;padding:24px;background:white;border:1px solid gray;z-index:1}</style>
      <aside aria-label="Platform sidebar"><span>Experiential</span><nav aria-label="Platform">${links}</nav>
        <a href="/no-content">No-content navigation</a>
        <button onclick="document.body.classList.toggle('collapsed')">Toggle sidebar</button>
        <button onclick="document.getElementById('offer').hidden=false">Show credit offer</button>
        <div id="offer" data-exp-code-overlay hidden style="top:auto;bottom:50px;left:80px;width:230px">Credit offer <button onclick="this.parentElement.hidden=true">Dismiss offer</button></div>
        <button onclick="document.querySelector('dialog').showModal()">Open dialog</button>
        <dialog><button onclick="this.parentElement.close()">Close dialog</button></dialog>
        <button onclick="document.documentElement.dataset.theme=document.documentElement.dataset.theme==='dark'?'light':'dark'">Change appearance</button>
        ${user ? '<button onclick="document.getElementById(&quot;account-popup&quot;).hidden=false">Account menu</button>' : '<a href="/signin?next=%2Fchat">Log in</a>'}
        <div data-exp-code-overlay id="account-popup" hidden><p id="account">${account ? account.email + " " + account.organization.name : "Signed out"}</p>
          <a href="/settings">Settings</a><a href="/test/studio">Switch organization</a>
          <button onclick="fetch('/auth/sign-out',{method:'POST'}).then(r=>{if(r.ok)location.href='/'})">Sign out</button>
          <button onclick="this.parentElement.hidden=true">Close menu</button></div>
      </aside><main>${path === "/chat" ? chat : "<h1>" + path + "</h1>"}
      ${path === "/signin" ? '<a href="/test/alice">Sign in as Alice</a><a href="/test/bob">Sign in as Bob</a>' : ""}
      ${path === "/models" ? '<button id="open-chat">Open Chat in page</button>' : ""}</main>
      <script>document.querySelector('#open-chat')?.addEventListener('click',async()=>{
        const response=await fetch('/chat?model=fake-model');
        const html=new DOMParser().parseFromString(await response.text(),'text/html');
        history.pushState({},'', '/chat?model=fake-model');
        document.querySelector('main').replaceChildren(...html.querySelector('main').children);
        document.querySelectorAll('nav a').forEach(a=>{if(a.pathname==='/chat')a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')});
      })</script></html>`);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { origin: "http://127.0.0.1:" + (server.address() as AddressInfo).port, grants, revoked, requests,
    close: () => { server.closeAllConnections(); return new Promise<void>((resolve) => server.close(() => resolve())); } };
}
