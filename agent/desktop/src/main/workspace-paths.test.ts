import { EventEmitter } from "node:events";
import { mkdir, mkdtemp, rm, symlink } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import type { ChildProcess } from "node:child_process";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { serveDesktopTools } from "./connector-tools.js";
import type { ConfirmTool } from "./tool-approvals.js";
import { localSensitivity, outsideWorkspace, plainRead, readsSecretFile } from "./workspace-paths.js";

let root: string;
let workspace: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "workspace-paths-"));
  workspace = join(root, "chat");
  await mkdir(join(workspace, "src"), { recursive: true });
  await mkdir(join(root, "elsewhere"));
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

it("judges file paths against the chat's folder, following links and ~", async () => {
  await symlink(join(root, "elsewhere"), join(workspace, "out"));
  for (const inside of ["notes.md", "src/new/file.ts", join(workspace, "a.txt"), "./src/../b.txt"]) expect(outsideWorkspace(workspace, inside), inside).toBe(false);
  for (const outside of ["../x.txt", join(root, "elsewhere", "y"), "/etc/hosts", "out/escape.txt", "~/.ssh/config", "src/../../z"]) expect(outsideWorkspace(workspace, outside), outside).toBe(true);
  expect(outsideWorkspace(homedir(), "~/inside.txt")).toBe(false);
  expect(localSensitivity(workspace, "write", { path: "../x" })).toBe("outside-workspace");
  expect(localSensitivity(workspace, "edit", { file_path: "/tmp/x" })).toBe("outside-workspace");
  expect(localSensitivity(workspace, "read", { path: "/etc/hosts" })).toBeUndefined();
  expect(localSensitivity(workspace, "write", { path: "ok.md" })).toBeUndefined();
});

it("keeps saved secrets out of read and grep", () => {
  expect(readsSecretFile(workspace, "read", { path: ".secrets/API_KEY" })).toBe(true);
  expect(readsSecretFile(workspace, "read", { path: join(workspace, ".secrets", "API_KEY") })).toBe(true);
  expect(readsSecretFile(workspace, "grep", { pattern: "sk-" })).toBe(true);
  expect(readsSecretFile(workspace, "grep", { pattern: "x", path: "." })).toBe(true);
  expect(readsSecretFile(workspace, "grep", { pattern: "x", path: "src" })).toBe(false);
  expect(readsSecretFile(workspace, "read", { path: "src/a.ts" })).toBe(false);
  expect(readsSecretFile(workspace, "bash", { command: "cat .secrets/API_KEY" })).toBe(false);
});

/** A run's pipe, as the runner would use it: send a request, read the reply. */
function pipe() {
  const child = Object.assign(new EventEmitter(), { connected: true, replies: [] as unknown[] }) as EventEmitter & { connected: boolean; replies: unknown[]; send: (message: unknown, done: () => void) => boolean };
  child.send = (message, done) => { child.replies.push(message); done(); return true; };
  return child;
}

it("marks the host review of an outside write as sensitive and refuses a secret read before asking", async () => {
  const child = pipe();
  const confirm = vi.fn<ConfirmTool>(async () => true);
  serveDesktopTools(child as unknown as ChildProcess, [], workspace, confirm, new AbortController().signal);
  child.emit("message", { kind: "local-tool-review", id: "a1", name: "write", args: { path: "../escape.txt", content: "x" } });
  child.emit("message", { kind: "local-tool-review", id: "a2", name: "write", args: { path: "inside.txt", content: "x" } });
  child.emit("message", { kind: "local-tool-review", id: "a3", name: "read", args: { path: ".secrets/TOKEN" } });
  await vi.waitFor(() => expect(child.replies).toHaveLength(3));
  expect(confirm.mock.calls.map(([request]) => [request.arguments.path, request.sensitive])).toEqual([["../escape.txt", "outside-workspace"], ["inside.txt", undefined]]);
  expect(child.replies).toContainEqual({ kind: "tools-result", id: "a3", error: expect.stringContaining("Saved secrets are not read into the chat") });
});

it("follows a link whose target does not exist yet", async () => {
  await symlink(join(root, "outside-new.txt"), join(workspace, "notes.txt"));
  expect(outsideWorkspace(workspace, "notes.txt")).toBe(true);
  expect(localSensitivity(workspace, "write", { path: "notes.txt" })).toBe("outside-workspace");
});

it("counts a loop of links, or a chain too long to follow, as outside", async () => {
  await symlink(join(workspace, "b"), join(workspace, "a"));
  await symlink(join(workspace, "a"), join(workspace, "b"));
  expect(outsideWorkspace(workspace, "a")).toBe(true);
  for (let index = 0; index < 45; index++) await symlink(index === 44 ? join(root, "outside.txt") : join(workspace, `link-${index + 1}`), join(workspace, `link-${index}`));
  expect(outsideWorkspace(workspace, "link-0")).toBe(true);
});

it("follows a dangling link through another link before any '..' in its target", async () => {
  await symlink(join(root, "elsewhere"), join(workspace, "redirect"));
  await symlink("redirect/../new.txt", join(workspace, "notes.txt"));
  expect(outsideWorkspace(workspace, "notes.txt")).toBe(true);
});

it("lets a plain read or listing inside the chat's folder through, never outside it or into its secrets", async () => {
  await symlink(join(root, "elsewhere"), join(workspace, "out"));
  expect(plainRead(workspace, "read", { path: "hello.md" })).toBe(true);
  expect(plainRead(workspace, "ls", {})).toBe(true);
  expect(plainRead(workspace, "ls", { path: "." })).toBe(true);
  expect(plainRead(workspace, "find", { pattern: "*.md", path: "src" })).toBe(true);
  expect(plainRead(workspace, "grep", { pattern: "x", path: "src" })).toBe(true);
  expect(plainRead(workspace, "find", { pattern: "*" })).toBe(true);
  await mkdir(join(workspace, ".secrets"));
  for (const [tool, args] of [["read", {}], ["read", { path: "/etc/hosts" }], ["ls", { path: ".." }], ["read", { path: "out/y" }], ["read", { path: ".secrets/KEY" }],
    ["ls", { path: ".secrets" }], ["find", { pattern: "*" }], ["grep", { pattern: "x" }], ["write", { path: "a.md" }], ["bash", { command: "ls" }]] as const) {
    expect(plainRead(workspace, tool, args), `${tool} ${JSON.stringify(args)}`).toBe(false);
  }
});
