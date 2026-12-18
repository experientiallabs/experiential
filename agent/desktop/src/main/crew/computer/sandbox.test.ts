import { chmod, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { LocalSandboxes, sandboxName, type Exec } from "./sandbox.js";

let bin: string;
beforeEach(async () => {
  bin = await mkdtemp(join(tmpdir(), "sandbox-bin-"));
  await writeFile(join(bin, "docker"), "#!/bin/sh\n");
  await chmod(join(bin, "docker"), 0o755);
});
afterEach(async () => { await rm(bin, { recursive: true, force: true }); });

/** A fake runtime: answers `version`, `inspect` and records every other call. */
function fakeDocker(state: { exists: boolean; running: boolean }) {
  const calls: string[][] = [];
  const exec: Exec = async (_file, args) => {
    calls.push(args);
    switch (args[0]) {
      case "version": return { code: 0, stdout: "27.1.0\n", stderr: "" };
      case "inspect": return state.exists ? { code: 0, stdout: `${state.running}|/data/sandbox/bot\n`, stderr: "" } : { code: 1, stdout: "", stderr: "Error: No such object" };
      case "run": state.exists = true; state.running = true; return { code: 0, stdout: "id\n", stderr: "" };
      case "start": state.running = true; return { code: 0, stdout: "", stderr: "" };
      case "stop": state.running = false; return { code: 0, stdout: "", stderr: "" };
      case "rm": state.exists = false; return { code: 0, stdout: "", stderr: "" };
      case "exec": return { code: 2, stdout: "hello\n", stderr: "warning\n" };
      default: return { code: 1, stdout: "", stderr: "unknown" };
    }
  };
  return { exec, calls };
}

it("finds a running runtime, creates the bot's sandbox with only its folder mounted, and runs commands in it", async () => {
  const state = { exists: false, running: false };
  const docker = fakeDocker(state);
  const sandboxes = new LocalSandboxes(docker.exec, { PATH: bin });
  expect(await sandboxes.detect()).toEqual({ name: "docker", path: join(bin, "docker"), version: "27.1.0" });
  expect(await sandboxes.status("Bot-1234-abcd")).toMatchObject({ state: "missing", name: sandboxName("Bot-1234-abcd") });
  expect((await sandboxes.create("Bot-1234-abcd", "/data/sandbox/bot")).state).toBe("running");
  const run = docker.calls.find((args) => args[0] === "run")!;
  expect(run).toEqual(expect.arrayContaining(["--volume", "/data/sandbox/bot:/work", "--name", "exp-crew-bot1234abcd", "debian:stable-slim"]));
  expect(run.filter((arg) => arg === "--volume")).toHaveLength(1);
  expect(await sandboxes.run("Bot-1234-abcd", "echo hello", 5000, new AbortController().signal)).toEqual({ code: 2, output: "hello\n\nwarning\n" });
  expect(docker.calls.at(-1)).toEqual(["exec", "--workdir", "/work", "exp-crew-bot1234abcd", "sh", "-lc", "echo hello"]);
  expect((await sandboxes.stop("Bot-1234-abcd")).state).toBe("stopped");
  // A stopped sandbox starts again for a command.
  await sandboxes.run("Bot-1234-abcd", "true", 5000, new AbortController().signal);
  expect(docker.calls.some((args) => args[0] === "start")).toBe(true);
  expect((await sandboxes.remove("Bot-1234-abcd")).state).toBe("missing");
  await expect(sandboxes.run("Bot-1234-abcd", "true", 5000, new AbortController().signal)).rejects.toThrow(/no sandbox yet/);
});

it("reports no runtime when none is installed or its engine is not running", async () => {
  const exec = vi.fn<Exec>(async () => ({ code: 1, stdout: "", stderr: "Cannot connect to the Docker daemon" }));
  const sandboxes = new LocalSandboxes(exec, { PATH: bin });
  expect(await sandboxes.detect()).toBeNull();
  expect((await sandboxes.status("bot")).runtime).toBeNull();
  await expect(sandboxes.create("bot", "/tmp/x")).rejects.toThrow(/Start Docker Desktop or Podman/);
  const empty = new LocalSandboxes(exec, { PATH: join(bin, "missing") });
  sandboxes.refresh();
  expect(await empty.detect()).toBeNull();
});

it("runs every bot's commands in one container when private desktops are shared", async () => {
  const { setSandboxIsolation, containerFor, SHARED_SANDBOX } = await import("./sandbox.js");
  const docker = fakeDocker({ exists: true, running: true });
  const sandboxes = new LocalSandboxes(docker.exec, { PATH: bin });
  try {
    setSandboxIsolation("shared");
    expect(containerFor("Bot-1")).toBe(SHARED_SANDBOX);
    await sandboxes.run("Bot-1", "true", 5000, new AbortController().signal);
    expect(docker.calls.at(-1)).toEqual(["exec", "--workdir", "/work", SHARED_SANDBOX, "sh", "-lc", "true"]);
    // Deleting a bot never deletes the shared container.
    await sandboxes.remove("Bot-1");
    expect(docker.calls.find((args) => args[0] === "rm")).toEqual(["rm", "--force", sandboxName("Bot-1")]);
  } finally { setSandboxIsolation("per-bot"); }
  expect(containerFor("Bot-1")).toBe(sandboxName("Bot-1"));
});
