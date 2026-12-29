import { EventEmitter } from "node:events";
import { mkdir, mkdtemp, rm, symlink } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import type { ChildProcess } from "node:child_process";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { serveDesktopTools } from "./connector-tools.js";
import type { ConfirmTool } from "./tool-approvals.js";
import { localSensitivity, outsideWorkspace } from "./workspace-paths.js";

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

/** A run's pipe, as the runner would use it: send a request, read the reply. */
function pipe() {
  const child = Object.assign(new EventEmitter(), { connected: true, replies: [] as unknown[] }) as EventEmitter & { connected: boolean; replies: unknown[]; send: (message: unknown, done: () => void) => boolean };
  child.send = (message, done) => { child.replies.push(message); done(); return true; };
  return child;
}

it("marks the host review of an outside write as sensitive", async () => {
  const child = pipe();
  const confirm = vi.fn<ConfirmTool>(async () => true);
  serveDesktopTools(child as unknown as ChildProcess, [], workspace, confirm, new AbortController().signal);
  child.emit("message", { kind: "local-tool-review", id: "a1", name: "write", args: { path: "../escape.txt", content: "x" } });
  child.emit("message", { kind: "local-tool-review", id: "a2", name: "write", args: { path: "inside.txt", content: "x" } });
  await vi.waitFor(() => expect(child.replies).toHaveLength(2));
  expect(confirm.mock.calls.map(([request]) => [request.arguments.path, request.sensitive])).toEqual([["../escape.txt", "outside-workspace"], ["inside.txt", undefined]]);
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
