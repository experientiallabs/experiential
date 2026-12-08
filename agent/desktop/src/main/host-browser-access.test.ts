import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { HostBrowserAccess } from "./host-browser-access.js";

const open = (url = "https://one.example/") => ({ action: "open", url });
const turn = () => new AbortController().signal;
let root: string;
let access: HostBrowserAccess;
afterEach(async () => { await access?.close(); if (root) await rm(root, { recursive: true, force: true }); });
async function setup() {
  root = await mkdtemp(join(tmpdir(), "exp-browser-grants-"));
  const approve = vi.fn(async (_title: string, _signal: AbortSignal) => true);
  const window = { act: vi.fn(async () => "page outline"), close: vi.fn(async () => {}) };
  const launch = vi.fn(async (_closed: () => void, _signal: AbortSignal) => window);
  const path = join(root, "browser-access.json");
  access = new HostBrowserAccess(path, approve, launch, () => {});
  await access.initialize();
  return { approve, launch, window, path };
}

it("gates launches, retains grants across sites and turns, and isolates chats and restarts", async () => {
  const { approve, launch, window, path } = await setup();
  await expect(access.request("a", "Chat A", open(), turn())).rejects.toThrow("off");
  expect(approve).not.toHaveBeenCalled();
  await access.setting(true);
  for (const url of ["file:///tmp/local", "javascript:alert(1)", "https://user:password@example.org/"]) {
    await expect(access.request("a", "Chat A", open(url), turn())).rejects.toThrow();
  }
  expect(launch).not.toHaveBeenCalled();
  await access.request("a", "Chat A", open(), turn());
  await access.request("a", "Chat A", open("https://two.example/"), turn());
  await access.request("a", "Chat A", { action: "read" }, turn());
  expect(approve).toHaveBeenCalledTimes(1);
  expect(launch).toHaveBeenCalledTimes(1);
  await access.request("b", "Chat B", open(), turn());
  expect(approve).toHaveBeenCalledTimes(2);
  expect(access.activeChats).toEqual(["a", "b"]);
  await access.close();
  expect(window.close).toHaveBeenCalledTimes(2);
  access = new HostBrowserAccess(path, approve, launch, () => {});
  await access.initialize();
  expect(access.enabled).toBe(true);
  expect(access.activeChats).toEqual([]);
  await access.request("a", "Chat A", open(), turn());
  expect(approve).toHaveBeenCalledTimes(3);
});

it("honors denial and takeover during a turn, leaving the handed-back window usable", async () => {
  const { approve, launch, window } = await setup();
  await access.setting(true);
  const first = turn();
  approve.mockResolvedValueOnce(false);
  await expect(access.request("a", "A", open(), first)).rejects.toThrow("declined");
  await expect(access.request("a", "A", open(), first)).rejects.toThrow("ended");
  expect(approve).toHaveBeenCalledTimes(1);
  expect(launch).not.toHaveBeenCalled();
  const next = turn();
  await access.request("a", "A", open(), next);
  access.end("a", true);
  expect(access.activeChats).toEqual([]);
  expect(window.close).not.toHaveBeenCalled();
  await expect(access.request("a", "A", open(), next)).rejects.toThrow("ended");
  launch.mock.calls[0]![0]();
  await access.close();
  expect(window.close).not.toHaveBeenCalled();
});

it("cancels pending approval and refuses stale grants when the preference is toggled", async () => {
  const { approve, launch, path } = await setup();
  await writeFile(path, "broken");
  await access.initialize();
  expect(access.enabled).toBe(false);
  await access.setting(true);
  let answer!: (value: boolean) => void;
  approve.mockImplementationOnce(() => new Promise((resolve) => { answer = resolve; }));
  const first = turn();
  const pending = access.request("a", "A", open(), first);
  await access.setting(false);
  await access.setting(true);
  answer(true);
  await expect(pending).rejects.toThrow("stopped");
  expect(launch).not.toHaveBeenCalled();
  await expect(access.request("a", "A", open(), first)).rejects.toThrow("ended");
});

it("ends active access on browser close and suppresses raw driver errors", async () => {
  const { launch, window } = await setup();
  await access.setting(true);
  const first = turn();
  await access.request("a", "A", open(), first);
  window.act.mockRejectedValueOnce(new Error("private form value"));
  await expect(access.request("a", "A", { action: "read" }, first)).rejects.toThrow("Read the page again");
  launch.mock.calls[0]![0]();
  expect(access.activeChats).toEqual([]);
  await expect(access.request("a", "A", open(), first)).rejects.toThrow("ended");
});
