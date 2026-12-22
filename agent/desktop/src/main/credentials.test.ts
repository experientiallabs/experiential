import { mkdtemp, readFile, readdir, rm } from "node:fs/promises";
import * as filesystem from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { DesktopCredentials } from "./credentials.js";

vi.mock("node:fs/promises", async (original) => {
  const filesystem = await original<typeof import("node:fs/promises")>();
  return { ...filesystem, writeFile: vi.fn(filesystem.writeFile) };
});

const saved = { hostedKey: "xpl_test_credential", savedAt: "today", keyName: "test" };
let root: string;
afterEach(async () => { vi.restoreAllMocks(); if (root) await rm(root, { recursive: true, force: true }); });
async function setup() {
  root = await mkdtemp(join(tmpdir(), "exp-desktop-credentials-"));
  const encryption = {
    available: vi.fn(async () => true),
    encrypt: vi.fn(async (_value: string) => Buffer.from("encrypted fixture")),
    decrypt: vi.fn(async (_value: Buffer) => JSON.stringify(saved)),
  };
  return { encryption, store: new DesktopCredentials(join(root, "login.enc"), encryption) };
}
it("persists only the OS encryption result and decrypts saved logins on read", async () => {
  const { store, encryption } = await setup();
  expect(await store.read()).toBeNull();
  await store.save(saved);
  expect(encryption.encrypt).toHaveBeenCalledWith(JSON.stringify(saved));
  expect(await readFile(store.path, "utf8")).toBe("encrypted fixture");
  expect(await readdir(root)).toEqual(["login.enc"]);
  expect(await store.read()).toEqual({ ...saved, catalogId: expect.stringMatching(/^[a-f0-9]{64}$/) });
  expect(encryption.decrypt).toHaveBeenCalledWith(Buffer.from("encrypted fixture"));
});
it("never falls back to plaintext when protected storage is unavailable", async () => {
  const { store, encryption } = await setup();
  encryption.available.mockResolvedValue(false);
  await expect(store.save(saved)).rejects.toThrow("Secure credential storage is unavailable");
  expect(encryption.encrypt).not.toHaveBeenCalled();
  expect(await readdir(root)).toEqual([]);
});
it("leaves the old encrypted account intact if saving fails or is cancelled", async () => {
  const { store, encryption } = await setup();
  await store.save(saved);
  encryption.encrypt.mockRejectedValueOnce(new Error("Key store locked"));
  await expect(store.save({ ...saved, hostedKey: "xpl_new_account" })).rejects.toThrow("Key store locked");
  const controller = new AbortController();
  encryption.encrypt.mockImplementationOnce(async () => { controller.abort(); return Buffer.from("new encrypted account"); });
  await expect(store.save({ ...saved, hostedKey: "xpl_new_account" }, controller.signal)).rejects.toThrow();
  expect(await readFile(store.path, "utf8")).toBe("encrypted fixture");
  expect(await readdir(root)).toEqual(["login.enc"]);
});
it("reports an inaccessible saved account without exposing decrypted contents", async () => {
  const { store, encryption } = await setup();
  await store.save(saved);
  encryption.decrypt.mockRejectedValueOnce(new Error("Key store locked"));
  await expect(store.read()).rejects.toThrow("cannot be unlocked");
  encryption.decrypt.mockResolvedValueOnce("invalid sensitive contents");
  await expect(store.read()).rejects.toThrow("cannot be unlocked");
});
it("honors cancellation at the last asynchronous boundary before committing", async () => {
  const { store, encryption } = await setup();
  await store.save(saved);
  const controller = new AbortController();
  encryption.encrypt.mockResolvedValue(Buffer.from("new encrypted account"));
  const { writeFile: write } = await vi.importActual<typeof import("node:fs/promises")>("node:fs/promises");
  vi.mocked(filesystem.writeFile).mockImplementationOnce(async (...args) => { await write(...args); controller.abort(); });
  await expect(store.save({ ...saved, hostedKey: "xpl_new_account" }, controller.signal)).rejects.toThrow();
  expect(await readFile(store.path, "utf8")).toBe("encrypted fixture");
  expect(await readdir(root)).toEqual(["login.enc"]);
});
it("signs out by removing only the saved login, and twice is harmless", async () => {
  const { store } = await setup();
  await store.save(saved);
  await store.clear();
  expect(await readdir(root)).toEqual([]);
  expect(await store.read()).toBeNull();
  await expect(store.clear()).resolves.toBeUndefined();
});
