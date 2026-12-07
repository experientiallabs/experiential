import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { verifyKey } from "../../../src/auth/login.js";
import type { PlatformAccount } from "../shared.js";
import { DesktopCredentials } from "./credentials.js";
import { PlatformAccountSession, trustedEndpoint } from "./platform-account.js";

vi.mock("../../../src/auth/login.js", async (original) => ({
  ...await original<typeof import("../../../src/auth/login.js")>(), verifyKey: vi.fn(async () => 1)
}));
const org = { id: "org", name: "Org" };
const alice = { userId: "a", email: "alice@example.test", sessionId: "first", organization: org };
const bob = { ...alice, userId: "b", sessionId: "second" };
let dir: string;
afterEach(async () => { vi.clearAllMocks(); if (dir) await rm(dir, { recursive: true, force: true }); });

async function setup() {
  dir = await mkdtemp(join(tmpdir(), "desktop-session-"));
  const store = new DesktopCredentials(join(dir, "test"), { available: async () => true,
    encrypt: async (value) => Buffer.from(value), decrypt: async (value) => value.toString() });
  const server: { account: PlatformAccount | null; online: boolean; revokeStatus: number } = { account: alice, online: true, revokeStatus: 200 };
  const mutations: string[] = [];
  const request = async (url: string, options: RequestInit) => {
    expect(options.credentials).toBe("include");
    expect(options.redirect).toBe("error");
    if (!server.online) throw new Error("offline");
    if (options.method) mutations.push(options.method + " " + new URL(url).pathname);
    if (options.method === "POST") return Response.json({ secret: "xpl_test_account", apiKey: { id: "key" } });
    if (options.method === "DELETE") {
      if (url.includes("/api/keys/")) return Response.json({}, { status: server.revokeStatus });
      if (url.endsWith("/session")) server.account = null;
      return Response.json({});
    }
    return server.account ? Response.json(server.account) : new Response(null, { status: 401 });
  };
  const changed = vi.fn();
  const endBrowserSession = vi.fn(async () => { server.account = null; });
  const warning = vi.fn();
  const session = new PlatformAccountSession({}, store, request, changed, endBrowserSession, warning);
  return { session, store, server, mutations, changed, endBrowserSession, warning };
}

it("requires fresh account + org consent for an older unbound desktop login", async () => {
  const { session, store, mutations } = await setup();
  await store.save({ hostedKey: "xpl_legacy", keyName: "legacy", savedAt: "yesterday" });
  expect(await session.credentials()).toBeNull();
  await expect(session.authorize(bob)).rejects.toThrow("changed");
  expect(mutations).toEqual([]);
  await session.authorize(alice);
  expect((await session.credentials())?.binding).toMatchObject({ userId: "a", orgId: "org", sessionId: "first" });
  expect(mutations).toEqual(["POST /api/desktop/session"]);
});

it("blocks new work offline, retains the previous session on a transient error and forgets a confirmed change", async () => {
  const { session, store, server, changed, warning } = await setup();
  await session.authorize(alice);
  server.online = false;
  await expect(session.credentials()).rejects.toThrow("Could not reach");
  expect(changed).toHaveBeenCalledTimes(1);
  server.online = true;
  expect(await session.credentials()).toMatchObject({ hostedKey: "xpl_test_account" });
  server.account = bob;
  expect(await session.credentials()).toBeNull();
  expect(await store.read()).toBeNull();
  expect(changed).toHaveBeenCalledTimes(2);
  expect(warning).toHaveBeenCalledExactlyOnceWith(expect.stringContaining("original organization"));
});

it("discards a credential if the account changes while the gateway verifies it", async () => {
  const { session, store, server, mutations, warning } = await setup();
  vi.mocked(verifyKey).mockImplementationOnce(async () => { server.account = bob; return 1; });
  await expect(session.authorize(alice)).rejects.toThrow("changed during sign-in");
  expect(await store.read()).toBeNull();
  expect(mutations).toEqual(["POST /api/desktop/session"]);
  expect(warning).toHaveBeenCalledOnce();
});

it("requires secure storage before minting and revokes the connected grant on sign-out", async () => {
  const { session, store, mutations } = await setup();
  vi.spyOn(store, "requireEncryption").mockRejectedValueOnce(new Error("key store locked"));
  await expect(session.authorize(alice)).rejects.toThrow("key store locked");
  expect(mutations).toEqual([]);
  await session.authorize(alice);
  await session.logout();
  expect(mutations).toEqual(["POST /api/desktop/session", "DELETE /api/keys/key", "DELETE /api/desktop/session"]);
  expect(session.current).toBeNull();
  expect(await store.read()).toBeNull();
});

it("limits connections to TLS and explicit loopback development servers", () => {
  for (const value of ["http://platform.example.test", "https://user@platform.example.test", "file:///tmp"]) {
    expect(() => trustedEndpoint(value)).toThrow();
  }
  expect(trustedEndpoint("http://127.0.0.1:3000").port).toBe("3000");
});

it("signs both views out locally when the platform cannot confirm revocation", async () => {
  const { session, store, server, endBrowserSession } = await setup();
  await session.authorize(alice);
  server.online = false;
  expect(await session.logout()).toContain("could not confirm revocation");
  expect(endBrowserSession).toHaveBeenCalledOnce();
  expect(await store.read()).toBeNull();
  expect(session.current).toBeNull();
});

it("warns once when an expired session can no longer revoke the desktop key", async () => {
  const { session, store, server, warning, mutations } = await setup();
  await session.authorize(alice);
  server.account = null;
  expect(await session.logout()).toContain("could not confirm revocation");
  expect(warning).not.toHaveBeenCalled();
  expect(await store.read()).toBeNull();
  expect(mutations).toEqual(["POST /api/desktop/session"]);
});

it("warns when the previous organization hides a key during a switch", async () => {
  const { session, store, server, warning } = await setup();
  await session.authorize(alice);
  server.account = { ...alice, organization: { id: "new", name: "New" } };
  server.revokeStatus = 404;
  await session.refresh();
  await session.refresh();
  expect(warning).toHaveBeenCalledExactlyOnceWith(expect.stringContaining("original organization"));
  expect(await store.read()).toBeNull();
});
