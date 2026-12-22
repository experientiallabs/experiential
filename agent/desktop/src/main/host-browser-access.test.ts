import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { HostBrowserAccess } from "./host-browser-access.js";

const list = { action: "list_tabs" };
const navigate = (url: string) => ({ action: "navigate", url });
const turn = () => new AbortController().signal;
let root: string;
let access: HostBrowserAccess;
afterEach(async () => { await access?.close(); if (root) await rm(root, { recursive: true, force: true }); });
async function setup() {
  root = await mkdtemp(join(tmpdir(), "exp-browser-grants-"));
  const approve = vi.fn(async (_title: string, _signal: AbortSignal) => true);
  const session = { act: vi.fn(async () => "page outline"), disconnect: vi.fn(async () => {}) };
  const connect = vi.fn(async (_closed: () => void, _signal: AbortSignal, _title: string) => session);
  const path = join(root, "browser-access.json");
  access = new HostBrowserAccess(path, approve, connect, () => {});
  await access.initialize();
  return { approve, connect, session, path };
}

it("gates tab discovery, retains grants across sites and turns, and isolates chats and restarts", async () => {
  const { approve, connect, session, path } = await setup();
  await expect(access.request("a", "Chat A", list, turn())).rejects.toThrow("off");
  expect(approve).not.toHaveBeenCalled();
  await access.setting(true);
  for (const url of ["file:///tmp/local", "javascript:alert(1)", "https://user:password@example.org/"]) {
    await expect(access.request("a", "Chat A", navigate(url), turn())).rejects.toThrow();
    await expect(access.request("a", "Chat A", { action: "new_tab", url }, turn())).rejects.toThrow();
  }
  await expect(access.request("a", "Chat A", { action: "list_tabs", offset: -1 }, turn())).rejects.toThrow("offset");
  await expect(access.request("a", "Chat A", navigate("https://example.org"), turn())).rejects.toThrow("list_tabs");
  expect(connect).not.toHaveBeenCalled();
  await access.request("a", "Chat A", list, turn());
  await access.request("a", "Chat A", navigate("https://two.example/"), turn());
  await access.request("a", "Chat A", { action: "read" }, turn());
  expect(approve).toHaveBeenCalledTimes(1);
  expect(connect).toHaveBeenCalledTimes(1);
  await access.request("b", "Chat B", { action: "new_tab", url: "https://two.example/" }, turn());
  await access.request("b", "Chat B", list, turn());
  expect(approve).toHaveBeenCalledTimes(2);
  expect(connect.mock.calls.map(([, , title]) => title)).toEqual(["Chat A", "Chat B"]);
  expect(access.activeChats).toEqual(["a", "b"]);
  await access.close();
  expect(session.disconnect).toHaveBeenCalledTimes(2);
  access = new HostBrowserAccess(path, approve, connect, () => {});
  await access.initialize();
  expect(access.enabled).toBe(true);
  expect(access.activeChats).toEqual([]);
  await access.request("a", "Chat A", list, turn());
  expect(approve).toHaveBeenCalledTimes(3);
});

it("honors denial and takeover during a turn, disconnecting immediately on takeover", async () => {
  const { approve, connect, session } = await setup();
  await access.setting(true);
  const first = turn();
  approve.mockResolvedValueOnce(false);
  await expect(access.request("a", "A", list, first)).rejects.toThrow("declined");
  await expect(access.request("a", "A", list, first)).rejects.toThrow("ended");
  expect(approve).toHaveBeenCalledTimes(1);
  expect(connect).not.toHaveBeenCalled();
  const next = turn();
  await access.request("a", "A", list, next);
  access.end("a");
  expect(access.activeChats).toEqual([]);
  expect(session.disconnect).toHaveBeenCalledTimes(1);
  await expect(access.request("a", "A", list, next)).rejects.toThrow("ended");
  connect.mock.calls[0]![0]();
  await access.close();
  expect(session.disconnect).toHaveBeenCalledTimes(1);
});

it("cancels pending approval and refuses stale grants when the preference is toggled", async () => {
  const { approve, connect, path } = await setup();
  await writeFile(path, "broken");
  await access.initialize();
  expect(access.enabled).toBe(false);
  await access.setting(true);
  let answer!: (value: boolean) => void;
  approve.mockImplementationOnce(() => new Promise((resolve) => { answer = resolve; }));
  const first = turn();
  const pending = access.request("a", "A", list, first);
  await access.setting(false);
  await access.setting(true);
  answer(true);
  await expect(pending).rejects.toThrow("stopped");
  expect(connect).not.toHaveBeenCalled();
  await expect(access.request("a", "A", list, first)).rejects.toThrow("ended");
});

it("ends active access on browser close and suppresses raw driver errors", async () => {
  const { connect, session } = await setup();
  await access.setting(true);
  const first = turn();
  await access.request("a", "A", list, first);
  session.act.mockRejectedValueOnce(new Error("private form value"));
  await expect(access.request("a", "A", { action: "read" }, first)).rejects.toThrow("Read the page again");
  connect.mock.calls[0]![0]();
  expect(access.activeChats).toEqual([]);
  await expect(access.request("a", "A", list, first)).rejects.toThrow("ended");
});

it("lets go of Chrome after a quiet spell, keeps the chat's permission, and lists the tabs it holds", async () => {
  root = await mkdtemp(join(tmpdir(), "exp-browser-grants-"));
  vi.useFakeTimers();
  try {
    const approve = vi.fn(async () => true);
    const session = { act: vi.fn(async () => "page outline"), disconnect: vi.fn(async () => {}), tabs: vi.fn(async () => [{ site: "example.org", title: "Example" }]) };
    const connect = vi.fn(async () => session);
    const changed = vi.fn();
    access = new HostBrowserAccess(join(root, "browser-access.json"), approve, connect, changed, 30_000);
    await access.initialize();
    await access.setting(true);
    await access.request("a", "Chat A", list, turn());
    expect(await access.tabs("a")).toEqual([{ site: "example.org", title: "Example" }]);
    expect(access.activeChats).toEqual(["a"]);
    await vi.advanceTimersByTimeAsync(29_000);
    expect(session.disconnect).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(2_000);
    expect(session.disconnect).toHaveBeenCalledTimes(1);
    expect(access.activeChats).toEqual([]);
    expect(await access.tabs("a")).toEqual([]);
    // The next action reconnects without asking again.
    await access.request("a", "Chat A", { action: "read" }, turn());
    expect(approve).toHaveBeenCalledTimes(1);
    expect(connect).toHaveBeenCalledTimes(2);
  } finally { vi.useRealTimers(); }
});
