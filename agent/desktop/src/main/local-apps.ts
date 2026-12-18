import { execFile } from "node:child_process";
import { readFile } from "node:fs/promises";

/** A server a chat's shell commands started and left running, listening on this computer. */
export interface LocalApp { pid: number; group: number; command: string; ports: number[]; url: string }

type Run = (file: string, args: string[]) => Promise<string>;
const run: Run = (file, args) => new Promise((resolve) => {
  execFile(file, args, { timeout: 8000, maxBuffer: 2 * 1024 * 1024 }, (_error, stdout) => resolve(String(stdout ?? "")));
});

/** The process groups a chat's shell commands ran in, from the runner's registry file. */
export async function registeredGroups(path: string): Promise<Set<number>> {
  try {
    const text = await readFile(path, "utf8");
    return new Set(text.split("\n").map((line) => Number(line.split(" ")[0])).filter((group) => Number.isSafeInteger(group) && group > 1));
  } catch { return new Set(); }
}

/** Listening TCP sockets by process: `lsof` (macOS and most Linux), else `ss` (Linux). */
export async function listeningPorts(exec: Run = run): Promise<Map<number, { command: string; ports: Set<number> }>> {
  const found = new Map<number, { command: string; ports: Set<number> }>();
  const lsof = await exec("lsof", ["-nP", "-iTCP", "-sTCP:LISTEN", "-Fpcn"]);
  if (lsof.trim()) {
    let pid = 0;
    for (const line of lsof.split("\n")) {
      const value = line.slice(1);
      if (line.startsWith("p")) { pid = Number(value); if (!found.has(pid)) found.set(pid, { command: "", ports: new Set() }); }
      else if (line.startsWith("c") && found.has(pid)) found.get(pid)!.command = value;
      else if (line.startsWith("n") && found.has(pid)) { const port = Number(value.slice(value.lastIndexOf(":") + 1)); if (port > 0) found.get(pid)!.ports.add(port); }
    }
    return found;
  }
  const ss = await exec("ss", ["-ltnpH"]);
  for (const line of ss.split("\n")) {
    const columns = line.trim().split(/\s+/);
    const address = columns[3];
    const users = line.match(/users:\(\("([^"]+)",pid=(\d+)/);
    if (!address || !users) continue;
    const pid = Number(users[2]);
    const entry = found.get(pid) ?? { command: users[1]!, ports: new Set<number>() };
    entry.ports.add(Number(address.slice(address.lastIndexOf(":") + 1)));
    found.set(pid, entry);
  }
  return found;
}

/** Each process's group and full command line. */
async function groups(pids: number[], exec: Run): Promise<Map<number, { group: number; command: string }>> {
  const result = new Map<number, { group: number; command: string }>();
  if (!pids.length) return result;
  const text = await exec("ps", ["-o", "pid=,pgid=,command=", "-p", pids.join(",")]);
  for (const line of text.split("\n")) {
    const match = line.trim().match(/^(\d+)\s+(\d+)\s+(.*)$/);
    if (match) result.set(Number(match[1]), { group: Number(match[2]), command: match[3]!.slice(0, 200) });
  }
  return result;
}

/** The servers a chat started: listening processes whose group its shell registered. */
export async function localApps(registry: string, exec: Run = run): Promise<LocalApp[]> {
  const registered = await registeredGroups(registry);
  if (!registered.size) return [];
  const listening = await listeningPorts(exec);
  const info = await groups([...listening.keys()], exec);
  const apps: LocalApp[] = [];
  for (const [pid, entry] of listening) {
    const process = info.get(pid);
    if (!process || !registered.has(process.group) || !entry.ports.size) continue;
    const ports = [...entry.ports].sort((a, b) => a - b);
    apps.push({ pid, group: process.group, command: process.command || entry.command, ports, url: `http://localhost:${ports[0]}` });
  }
  return apps.sort((a, b) => a.ports[0]! - b.ports[0]!);
}

/** Stops one server's process group, only when the chat's shell registered it. */
export async function stopLocalApp(registry: string, group: number, kill: (pid: number, signal: NodeJS.Signals) => void = process.kill): Promise<void> {
  if (!Number.isSafeInteger(group) || !(await registeredGroups(registry)).has(group)) throw new Error("This server was not started by this chat.");
  try { kill(-group, "SIGTERM"); }
  catch (error) { if ((error as NodeJS.ErrnoException).code !== "ESRCH") throw new Error("Could not stop this server."); }
}
