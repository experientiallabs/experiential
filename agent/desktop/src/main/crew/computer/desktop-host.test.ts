import { chmod, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import { EventEmitter } from "node:events";
import { afterEach, beforeEach, expect, it } from "vitest";
import { CliDesktopHost, parseInspect, runArguments, type Spawn, type Spawned } from "./desktop-host.js";
import { LocalSandboxes, type Exec } from "./sandbox.js";

let bin: string;
beforeEach(async () => {
  bin = await mkdtemp(join(tmpdir(), "desktop-bin-"));
  await writeFile(join(bin, "docker"), "#!/bin/sh\n");
  await chmod(join(bin, "docker"), 0o755);
});
afterEach(async () => { await rm(bin, { recursive: true, force: true }); });

const INSPECT = JSON.stringify([{
  Name: "/exp-crew-abc", State: { Status: "exited", Running: false, ExitCode: 1, Error: "boom" },
  Config: { Image: "exp-crew-desktop:1", Labels: { "exp-code.crew": "1" }, Env: ["EXP_VNC_PASSWORD=secret12", "PATH=/bin"] },
  Mounts: [{ Type: "bind", Source: "/data/bot", Destination: "/work", RW: true }, { Type: "volume", Name: "exp-crew-home-abc", Source: "/var/lib/x", Destination: "/home/desk", RW: true }],
  HostConfig: { Memory: 4294967296 }, NetworkSettings: { Ports: { "5900/tcp": [{ HostIp: "0.0.0.0", HostPort: "5901" }] } },
}]);

it("reads inspect output into facts", () => {
  const facts = parseInspect(INSPECT)!;
  expect(facts).toMatchObject({ name: "exp-crew-abc", status: "exited", running: false, exitCode: 1, error: "boom", image: "exp-crew-desktop:1", memory: 4294967296, published: ["0.0.0.0"] });
  expect(facts.env.EXP_VNC_PASSWORD).toBe("secret12");
  expect(facts.mounts[1]).toEqual({ source: "/var/lib/x", name: "exp-crew-home-abc", destination: "/home/desk", rw: true });
  expect(parseInspect("not json")).toBeNull();
});

it("runs a desktop with limits and labels, mounts read-only folders as such, and publishes no port", () => {
  const args = runArguments({ name: "exp-crew-a", image: "img", labels: { "exp-code.crew": "1" }, env: { A: "b" }, memory: "4g", cpus: "2",
    mounts: [{ source: "/data/a", destination: "/work" }, { source: "/Users/me/docs", destination: "/shared/docs", readOnly: true }] });
  expect(args).toEqual(expect.arrayContaining(["--memory", "4g", "--cpus", "2", "--label", "exp-code.crew=1", "--env", "A=b", "--volume", "/data/a:/work", "--volume", "/Users/me/docs:/shared/docs:ro"]));
  expect(args.some((arg) => arg === "-p" || arg === "--publish" || arg === "-P")).toBe(false);
  expect(args.at(-1)).toBe("img");
});

function fakeChild(output: string[], code: number): Spawned & { stdinData: Buffer[] } {
  const events = new EventEmitter();
  const stdout = new PassThrough(); const stderr = new PassThrough(); const stdin = new PassThrough();
  const stdinData: Buffer[] = [];
  stdin.on("data", (chunk: Buffer) => stdinData.push(chunk));
  setTimeout(() => { for (const line of output) stdout.write(`${line}\n`); stdout.end(); stderr.end(); if (code >= 0) events.emit("close", code); }, 5);
  return { stdin, stdout, stderr, stdinData, kill: () => { stdout.end(); events.emit("close", null); }, on: (event: string, listener: (...args: any[]) => void) => events.on(event, listener) } as Spawned & { stdinData: Buffer[] };
}

it("builds the image with progress, and opens a tunnel to the VNC server through exec", async () => {
  const exec: Exec = async (_file, args) => args[0] === "version" ? { code: 0, stdout: "27.1.0", stderr: "" } : { code: 0, stdout: "", stderr: "" };
  const spawned: string[][] = [];
  const spawn: Spawn = (_file, args) => { spawned.push(args); return args[0] === "build" ? fakeChild(["#1 [1/3] FROM debian", "#2 [2/3] RUN apt-get install", "#3 [3/3] RUN useradd desk"], 0) : fakeChild(["RFB 003.008"], -1); };
  const host = new CliDesktopHost(new LocalSandboxes(exec, { PATH: bin }), exec, spawn);
  const steps: number[] = [];
  await host.buildImage("exp-crew-desktop:abc", "FROM debian:stable-slim\n", (progress) => steps.push(progress.step));
  expect(steps).toEqual([1, 2, 3]);
  expect(spawned[0]).toEqual(expect.arrayContaining(["build", "--progress=plain", "--tag", "exp-crew-desktop:abc"]));
  const tunnel = await host.tunnel("exp-crew-a");
  expect(spawned[1]).toEqual(["exec", "--interactive", "exp-crew-a", "socat", "STDIO", "TCP:127.0.0.1:5900"]);
  const first = await new Promise<Buffer>((resolve) => tunnel.once("data", resolve));
  expect(first.toString()).toContain("RFB 003.008");
  tunnel.destroy();
});

it("reports a failed build with its last line", async () => {
  const exec: Exec = async (_file, args) => args[0] === "version" ? { code: 0, stdout: "27.1.0", stderr: "" } : { code: 0, stdout: "", stderr: "" };
  const spawn: Spawn = () => { const child = fakeChild([], 1); setTimeout(() => (child.stderr as PassThrough).write?.("E: Unable to locate package x11vnc\n"), 1); return child; };
  const host = new CliDesktopHost(new LocalSandboxes(exec, { PATH: bin }), exec, spawn);
  await expect(host.buildImage("t", "FROM x", () => {})).rejects.toThrow(/did not build/);
});
