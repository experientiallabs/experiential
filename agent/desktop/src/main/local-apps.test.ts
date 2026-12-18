import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { listeningPorts, localApps, stopLocalApp } from "./local-apps.js";

let dir: string;
let registry: string;
beforeEach(async () => { dir = await mkdtemp(join(tmpdir(), "apps-")); registry = join(dir, "processes.log"); await writeFile(registry, "4100 1700000000\n4200 1700000001\n"); });
afterEach(async () => { await rm(dir, { recursive: true, force: true }); });

const lsof = "p4101\ncnode\nn*:5173\nn[::1]:5173\np999\ncpostgres\nn127.0.0.1:5432\np4201\ncpython3\nn*:8000\n";
const ps = "4101 4100 node /work/node_modules/.bin/vite\n 999 999 /usr/lib/postgres\n4201 4200 python3 -m http.server 8000\n";
const exec = vi.fn(async (file: string) => file === "lsof" ? lsof : file === "ps" ? ps : "");

it("lists only the listening servers this chat's shell started", async () => {
  expect(await localApps(registry, exec)).toEqual([
    { pid: 4101, group: 4100, command: "node /work/node_modules/.bin/vite", ports: [5173], url: "http://localhost:5173" },
    { pid: 4201, group: 4200, command: "python3 -m http.server 8000", ports: [8000], url: "http://localhost:8000" },
  ]);
  expect(await localApps(join(dir, "none.log"), exec)).toEqual([]);
});

it("reads ss on Linux when lsof is missing", async () => {
  const ports = await listeningPorts(async (file) => file === "ss" ? 'LISTEN 0 511 0.0.0.0:3000 0.0.0.0:* users:(("node",pid=77,fd=20))\n' : "");
  expect(ports.get(77)).toEqual({ command: "node", ports: new Set([3000]) });
});

it("stops a registered group and refuses any other", async () => {
  const kill = vi.fn();
  await stopLocalApp(registry, 4100, kill);
  expect(kill).toHaveBeenCalledWith(-4100, "SIGTERM");
  await expect(stopLocalApp(registry, 999, kill)).rejects.toThrow(/not started by this chat/);
});
