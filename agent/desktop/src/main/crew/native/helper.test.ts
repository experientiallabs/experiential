import { chmod, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { NativeHelper, type HelperProcess } from "./helper.js";
import { onModifierHold, onModifierTaps } from "./modifier-hold.js";

let dir: string;
let path: string;
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), "native-"));
  path = join(dir, "crew-helper");
  await writeFile(path, "");
  await chmod(path, 0o755);
});
afterEach(async () => { await rm(dir, { recursive: true, force: true }); });

/** A fake helper process: answers like the Swift helper; `hang` stops answering pings. */
function fake(options: { ready?: boolean; hang?: boolean } = {}) {
  const children: (HelperProcess & { emitFlags(flags: string[]): void; exit(code: number): void; lines: string[] })[] = [];
  const spawn = () => {
    const stdout = new PassThrough();
    const exits: ((code: number | null) => void)[] = [];
    const lines: string[] = [];
    const child = {
      stdout, lines,
      stdin: { write: (line: string) => {
        lines.push(line);
        const request = JSON.parse(line) as { id: number; cmd: string };
        if (options.hang && request.cmd === "ping") return;
        const extra = request.cmd === "permissions" ? { accessibility: true, screen: false } : request.cmd === "pointer" ? { x: 5, y: 6 } : request.cmd === "element" ? { app: "Mail", role: "button", name: "Send" } : {};
        stdout.write(`${JSON.stringify({ id: request.id, ok: true, ...extra })}\n`);
      }, end: () => {} },
      kill: vi.fn(),
      on: (event: string, listener: (value: never) => void) => { if (event === "exit") exits.push(listener as (code: number | null) => void); return child; },
      emitFlags: (flags: string[]) => stdout.write(`${JSON.stringify({ type: "flags", flags })}\n`),
      exit: (code: number) => { for (const listener of exits) listener(code); },
    };
    children.push(child);
    if (options.ready !== false) setTimeout(() => stdout.write(`${JSON.stringify({ type: "ready", version: 1 })}\n`), 1);
    return child;
  };
  return { spawn, children };
}
const tick = (ms = 10) => new Promise((resolve) => setTimeout(resolve, ms));

it("is unavailable without a binary, and answers commands once started", async () => {
  expect(new NativeHelper({ path: null }).status.status).toBe("unavailable");
  await expect(new NativeHelper({ path: null }).start()).rejects.toThrow(/no native helper/);
  const { spawn, children } = fake();
  const helper = new NativeHelper({ path, spawn, pingMs: 1000 });
  expect(await helper.permissions()).toEqual({ accessibility: true, screen: false });
  expect(await helper.pointer()).toEqual({ x: 5, y: 6 });
  expect(await helper.element(5, 6)).toEqual({ app: "Mail", role: "button", name: "Send" });
  await helper.input({ kind: "click", x: 1, y: 2 });
  expect(JSON.parse(children[0]!.lines.at(-1)!)).toMatchObject({ cmd: "input", action: { kind: "click", x: 1, y: 2 } });
  expect(helper.status.status).toBe("running");
  helper.stop();
  expect(helper.status.status).toBe("stopped");
});

it("restarts a helper that dies or stops answering, and gives up after too many restarts", async () => {
  const { spawn, children } = fake();
  const states: string[] = [];
  const helper = new NativeHelper({ path, spawn, pingMs: 1000, maxRestarts: 2 });
  helper.onState((state) => states.push(state.status));
  await helper.start();
  children[0]!.exit(1);
  expect(helper.status).toMatchObject({ status: "restarting", restarts: 1 });
  await tick(300);
  expect(children).toHaveLength(2);
  expect(helper.status.status).toBe("running");
  children[1]!.exit(1);
  await tick(600);
  children[2]!.exit(1);
  expect(helper.status.status).toBe("stopped");
  expect(helper.status.problem).toMatch(/stopped after restarting 2 times/);
  expect(states).toContain("restarting");
  helper.stop();

  const hung = fake({ hang: true });
  const watched = new NativeHelper({ path, spawn: hung.spawn, pingMs: 20, timeoutMs: 30 });
  await watched.start();
  await tick(80);
  expect(hung.children[0]!.kill).toHaveBeenCalled();
  expect(watched.status.problem).toMatch(/stopped answering|did not answer/);
  watched.stop();
});

it("onModifierHold fires down after the hold and up on release, only for exactly those keys", async () => {
  const { spawn, children } = fake();
  const helper = new NativeHelper({ path, spawn });
  const down = vi.fn(); const up = vi.fn();
  const off = onModifierHold(helper, ["control", "option"], { down, up }, { holdMs: 30 });
  await tick();
  const child = children[0]!;
  child.emitFlags(["control", "option"]); await tick(10);
  child.emitFlags([]); await tick(40);
  expect(down).not.toHaveBeenCalled();
  child.emitFlags(["control", "option", "cmd"]); await tick(40);
  expect(down).not.toHaveBeenCalled();
  child.emitFlags(["control", "option"]); await tick(50);
  expect(down).toHaveBeenCalledTimes(1);
  child.emitFlags(["control"]); await tick();
  expect(up).toHaveBeenCalledTimes(1);
  off();
  helper.stop();
});

it("onModifierTaps fires on a quick triple tap of one key", async () => {
  const { spawn, children } = fake();
  const helper = new NativeHelper({ path, spawn });
  const tapped = vi.fn();
  onModifierTaps(helper, "control", 3, tapped);
  await tick();
  for (let n = 0; n < 3; n++) { children[0]!.emitFlags(["control"]); await tick(5); children[0]!.emitFlags([]); await tick(5); }
  expect(tapped).toHaveBeenCalledTimes(1);
  children[0]!.emitFlags(["control", "shift"]); await tick(5); children[0]!.emitFlags([]); await tick(5);
  expect(tapped).toHaveBeenCalledTimes(1);
  helper.stop();
});
