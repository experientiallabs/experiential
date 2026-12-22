import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer, type Server } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough, Readable } from "node:stream";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { CrewControlClient, readCrewDiscovery, resolveCrewDataDir } from "./crew-client.js";
import { CREW_EXIT, parseCrewDuration } from "./crew-args.js";
import { runCrewCommand } from "./crew.js";
import { SUBCOMMANDS, unknownSubcommandMessage } from "./run.js";
import { mayOpenTerminalUi } from "./early-input.js";
import { memoryKeyStore } from "../testing/crew-keychain.js";
import { setCrewKeyStore } from "./crew-keychain.js";

const TOKEN = `ect_abcdefabcdef_${"k".repeat(43)}`;

type Handler = (params: Record<string, unknown>) => unknown;

interface FakeCrew {
  dataDir: string;
  handlers: Record<string, Handler>;
  requests: { method: string; params: Record<string, unknown>; token: unknown }[];
  close(): Promise<void>;
}

/** A Crew app's control socket in a temp dir, answering with `handlers`; a thrown `{code}` is an error reply. */
async function startFakeCrew(handlers: Record<string, Handler>): Promise<FakeCrew> {
  const dataDir = await mkdtemp(join(tmpdir(), "cw-"));
  const share = join(dataDir, "crew", "share");
  await mkdir(share, { recursive: true });
  const socket = join(dataDir, "c.sock");
  const fake: FakeCrew = { dataDir, handlers, requests: [], close: async () => undefined };
  const server: Server = createServer((connection) => {
    let buffer = "";
    connection.setEncoding("utf8");
    connection.on("data", (chunk: string) => {
      buffer += chunk;
      let newline: number;
      while ((newline = buffer.indexOf("\n")) >= 0) {
        const request = JSON.parse(buffer.slice(0, newline)) as { id: number; token: unknown; method: string; params: Record<string, unknown> };
        buffer = buffer.slice(newline + 1);
        fake.requests.push({ method: request.method, params: request.params, token: request.token });
        const write = (value: unknown): void => void connection.write(`${JSON.stringify({ id: request.id, ...(value as object) })}\n`);
        if (request.method !== "pair" && request.method !== "hello" && request.token !== TOKEN) {
          write({ error: { code: "unauthorized", message: "Bad token." } });
          continue;
        }
        const handler = fake.handlers[request.method];
        if (handler === undefined) {
          write({ error: { code: "invalid", message: `Unknown method "${request.method}".` } });
          continue;
        }
        Promise.resolve()
          .then(() => handler(request.params))
          .then(
            (result) => write({ result }),
            (error: { code?: string; message?: string }) => write({ error: { code: error.code ?? "failed", message: error.message ?? "failed" } })
          );
      }
    });
    connection.on("error", () => undefined);
  });
  await new Promise<void>((resolve) => server.listen(socket, resolve));
  await writeFile(join(share, "control.json"), JSON.stringify({ protocol: 2, socket, pid: 1, version: "9.9.9" }), { mode: 0o600 });
  fake.close = async () => {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await rm(dataDir, { recursive: true, force: true });
  };
  return fake;
}

const refuse = (code: string, message: string) => () => {
  throw Object.assign(new Error(message), { code });
};

const bot = { kind: "bot", id: "b1", name: "Nova" };
const turn = (reply: string, extra: Record<string, unknown> = {}) => ({ runId: "r1", at: 0, prompt: "hi", reply, tools: [], status: "complete", credits: null, ...extra });

const HANDLERS: Record<string, Handler> = {
  hello: () => ({ protocol: 2, version: "9.9.9", headless: false, pairing: true }),
  health: () => ({ protocol: 2, version: "9.9.9", signedIn: true, models: 3, bots: 2, channels: 1, running: 0, headless: false }),
  status: () => ({ running: 1, entries: [{ kind: "bot", id: "b1", name: "Nova", state: "working", model: "experiential-large" }, { kind: "channel", id: "c1", name: "general", state: "idle", lead: "Nova" }] }),
  list: () => ({
    bots: [
      { id: "b1", name: "Nova", role: "Researcher", model: "experiential-large", color: "blue", working: true, unread: 2, paused: false },
      { id: "b2", name: "Rex", role: "Writer", model: "experiential-small", color: "red", working: false, unread: 0, paused: false }
    ],
    channels: [{ id: "c1", name: "general", lead: "Nova", members: ["Nova", "Rex"], responder: "lead", working: false, unread: 0, paused: false }]
  }),
  send: (params) => (params.wait === true ? { target: bot, status: "complete", runId: "r1", turn: turn(`echo: ${String(params.text)}`) } : { target: bot, runId: "r1", status: "started" }),
  transcript: () => ({ markdown: "# Nova\n\nhello\n", fileName: "nova.md" }),
  export: (params) => ({ markdown: `---\nkind: ${String(params.kind ?? "bot")}\n---\n`, fileName: "crew.md", removedSecrets: 1 })
};

interface Run {
  code: number;
  stdout: string;
  stderr: string;
}

async function crew(fake: FakeCrew | string, args: string[], stdin = "", env: NodeJS.ProcessEnv = { EXP_CODE_CREW_TOKEN: TOKEN }): Promise<Run> {
  let stdout = "";
  let stderr = "";
  const dataDir = typeof fake === "string" ? fake : fake.dataDir;
  const code = await runCrewCommand([...args, "--data-dir", dataDir], { EXP_CODE_HOME: join(dataDir, "home"), ...env }, {
    stdout: { write: (text: string) => (stdout += text) },
    stderr: { write: (text: string) => (stderr += text) },
    stdin: Readable.from([stdin]),
    signal: new AbortController().signal,
    cwd: typeof fake === "string" ? fake : fake.dataDir
  });
  return { code, stdout, stderr };
}

let fake: FakeCrew;
let keychain = memoryKeyStore();
beforeEach(async () => {
  // Never the real login keychain in tests.
  keychain = memoryKeyStore();
  setCrewKeyStore(keychain);
  fake = await startFakeCrew({ ...HANDLERS });
});
afterEach(async () => {
  setCrewKeyStore(undefined);
  await fake.close();
});

describe("discovery", () => {
  it("resolves the data dir from the flag, the environment, then the platform default", () => {
    expect(resolveCrewDataDir("/x", { EXP_CODE_DESKTOP_DATA: "/y" })).toBe("/x");
    expect(resolveCrewDataDir(undefined, { EXP_CODE_DESKTOP_DATA: "/y" })).toBe("/y");
    expect(resolveCrewDataDir(undefined, {}, "darwin", "/h")).toBe("/h/Library/Application Support/EXP Code Crew");
    expect(resolveCrewDataDir(undefined, {}, "linux", "/h")).toBe("/h/.config/EXP Code Crew");
    expect(resolveCrewDataDir(undefined, { XDG_CONFIG_HOME: "/c" }, "linux", "/h")).toBe("/c/EXP Code Crew");
  });

  it("reads the socket, and sends this client's key with every request", async () => {
    const discovery = await readCrewDiscovery(fake.dataDir);
    expect(discovery).not.toHaveProperty("token");
    expect(discovery.version).toBe("9.9.9");
    const client = await CrewControlClient.connect(discovery, TOKEN);
    const [a, b] = await Promise.all([client.request("health"), client.request("list")]);
    client.close();
    expect((a as { version: string }).version).toBe("9.9.9");
    expect((b as { bots: unknown[] }).bots).toHaveLength(2);
    expect(fake.requests.every((request) => request.token === TOKEN)).toBe(true);
  });

  it("exits 5 when the app is not running", async () => {
    const empty = await mkdtemp(join(tmpdir(), "cw-"));
    const missing = await crew(empty, ["list"]);
    expect(missing.code).toBe(CREW_EXIT.unavailable);
    expect(missing.stderr).toMatch(/^exp-code crew: .*exp-code crew open/);
    await rm(empty, { recursive: true, force: true });
    // A discovery file left by an app that is gone: the socket refuses.
    const dataDir = fake.dataDir;
    await fake.close();
    await mkdir(join(dataDir, "crew", "share"), { recursive: true });
    await writeFile(join(dataDir, "crew", "share", "control.json"), JSON.stringify({ protocol: 2, socket: join(dataDir, "gone.sock"), pid: 1, version: "1" }));
    const refused = await crew(dataDir, ["status"]);
    expect(refused.code).toBe(CREW_EXIT.unavailable);
    expect(refused.stderr).toContain("exp-code crew serve");
    fake = await startFakeCrew({ ...HANDLERS });
  });

  it("exits 4 without a key or on a refused one, and refuses keys inside a bot's run", async () => {
    const none = await crew(fake, ["list"], "", {});
    expect(none.code).toBe(CREW_EXIT.timeout);
    expect(none.stderr).toContain("exp-code crew login");
    const refused = await crew(fake, ["list"], "", { EXP_CODE_CREW_TOKEN: `ect_000000000000_${"z".repeat(43)}` });
    expect(refused).toMatchObject({ code: CREW_EXIT.timeout, stderr: "exp-code crew: Bad token.\n" });
    fake.handlers.pair = refuse("forbidden", "Nova may not control Crew.");
    const bot = await crew(fake, ["list"], "", { EXP_CODE_CREW_TOKEN: TOKEN, EXP_CODE_CREW_BOT_ID: "b1", EXP_CODE_CREW_RUN_ID: "r1" });
    expect(bot.code).toBe(CREW_EXIT.unavailable);
    expect(bot.stderr).toContain("bots allow-control");
    expect(fake.requests.at(-1)).toMatchObject({ method: "pair", params: { bot: { id: "b1", runId: "r1" } } });
    expect((await crew(fake, ["login"], "", { EXP_CODE_CREW_BOT_ID: "b1" })).code).toBe(CREW_EXIT.unavailable);
    const json = await crew(fake, ["list", "--json"], "", {});
    expect(JSON.parse(json.stdout)).toMatchObject({ ok: false, exitCode: 4, hint: "exp-code crew login" });
  });
});

describe("verbs", () => {
  it("lists bots then channels, as text or JSON", async () => {
    const text = await crew(fake, ["list"]);
    expect(text.code).toBe(0);
    expect(text.stdout.split("\n")[0]).toBe("Bots");
    expect(text.stdout).toMatch(/Nova\s+Researcher\s+experiential-large\s+working, 2 unread/);
    expect(text.stdout).toMatch(/Channels\n\s+#general\s+lead Nova\s+members Nova, Rex\s+idle/);
    const json = await crew(fake, ["list", "--json"]);
    expect(JSON.parse(json.stdout).channels[0].name).toBe("general");
    const quiet = await crew(fake, ["list", "--quiet"]);
    expect(quiet.stdout).toBe("Nova\nRex\n#general\n");
  });

  it("reports status, and exits 5 when signed out", async () => {
    const ok = await crew(fake, ["status"]);
    expect(ok.code).toBe(0);
    expect(ok.stdout).toContain("Crew app 9.9.9 is running. Signed in, 3 models.\n");
    expect(ok.stdout).toMatch(/Nova\s+working\s+experiential-large\n\s+#general\s+idle\s+lead Nova/);
    fake.handlers.health = () => ({ protocol: 2, version: "9.9.9", signedIn: false, models: 0, bots: 0, channels: 0, running: 0, headless: false });
    expect((await crew(fake, ["status"])).code).toBe(CREW_EXIT.unavailable);
  });

  it("sends and waits, printing the reply", async () => {
    const result = await crew(fake, ["send", "Nova", "hello there", "--wait", "--timeout", "90s", "--bot"]);
    expect(result).toMatchObject({ code: 0, stdout: "echo: hello there\n", stderr: "" });
    expect(fake.requests.at(-1)?.params).toEqual({ target: "Nova", kind: "bot", text: "hello there", wait: true, timeoutMs: 90_000, onInput: "exit" });
  });

  it("sends without waiting, and reads the message from stdin", async () => {
    const result = await crew(fake, ["send", "Nova", "-"], "from stdin");
    expect(result.stdout).toBe("Sent to Nova. Run r1.\n");
    expect(fake.requests.at(-1)?.params).toEqual({ target: "Nova", text: "from stdin" });
    expect((await crew(fake, ["send", "Nova", "-", "--quiet"], "x")).stdout).toBe("r1\n");
  });

  it("exits 3 when a tool approval or a question waits for the user", async () => {
    fake.handlers.send = () => ({ target: bot, status: "needs_input", runId: "r1", turn: turn("Working on it"), approval: { tool: "bash", provider: "Shell" } });
    const approval = await crew(fake, ["send", "Nova", "go", "--wait"]);
    expect(approval.code).toBe(CREW_EXIT.needsInput);
    expect(approval.stdout).toBe("Working on it\n");
    expect(approval.stderr).toContain("waiting for approval to use bash (Shell)");
    expect(approval.stderr).toContain("exp-code crew wait Nova --run r1");
    fake.handlers.send = () => ({ target: bot, status: "needs_input", runId: "r1", turn: turn("Which one?", { question: { text: "Pick", options: ["A", "B"] } }) });
    const question = await crew(fake, ["run", "Nova", "go"]);
    expect(question.code).toBe(CREW_EXIT.needsInput);
    expect(question.stderr).toContain("Nova asked: Pick Options: A; B.");
  });

  it("exits 4 on a timeout and 1 on a failed run", async () => {
    fake.handlers.wait = () => ({ target: bot, status: "timeout", runId: "r1", turn: null });
    const timeout = await crew(fake, ["wait", "Nova", "--run", "r1", "--timeout", "2m"]);
    expect(timeout.code).toBe(CREW_EXIT.timeout);
    expect(timeout.stderr).toContain("still working after 2m");
    expect(fake.requests.at(-1)?.params).toEqual({ target: "Nova", timeoutMs: 120_000, onInput: "exit", runId: "r1" });
    fake.handlers.wait = () => ({ target: bot, status: "error", runId: "r1", turn: turn("", { status: "error", error: "provider down" }) });
    const failed = await crew(fake, ["wait", "Nova"]);
    expect(failed.code).toBe(CREW_EXIT.failed);
    expect(failed.stderr).toContain("ended with an error: provider down");
  });

  it("exits 6 when the target is busy and 7 when it is unknown", async () => {
    fake.handlers.send = refuse("busy", "Nova is already working.");
    const busy = await crew(fake, ["send", "Nova", "x"]);
    expect(busy).toMatchObject({ code: CREW_EXIT.busy, stderr: "exp-code crew: Nova is already working.\n" });
    fake.handlers.stop = refuse("not_found", "No bot or channel is named \"Zed\".");
    expect((await crew(fake, ["stop", "Zed"])).code).toBe(CREW_EXIT.notFound);
  });

  it("refuses bad usage with exit 2", async () => {
    expect((await crew(fake, ["frob"])).code).toBe(CREW_EXIT.usage);
    expect((await crew(fake, ["send"])).code).toBe(CREW_EXIT.usage);
    expect((await crew(fake, ["send", "Nova", "x", "--bogus"])).code).toBe(CREW_EXIT.usage);
    expect((await crew(fake, ["send", "Nova", "x", "--timeout", "2h"])).stderr).toContain("at most 1h");
    expect((await crew(fake, ["send", "Nova", "x", "--token", "abc"])).stderr).toContain("visible to other users");
    expect((await crew(fake, ["edit", "Nova"])).stderr).toContain("cannot be rewound");
    expect((await crew(fake, ["bots", "frob"])).code).toBe(CREW_EXIT.usage);
    expect((await crew(fake, ["list", "--bot", "--channel"])).code).toBe(CREW_EXIT.usage);
    expect(fake.requests).toHaveLength(0);
  });

  it("prints help without the app", async () => {
    const empty = "/nonexistent-crew-dir";
    const help = await crew(empty, ["help"]);
    expect(help.code).toBe(0);
    expect(help.stdout).toContain("Usage: exp-code crew VERB");
    expect((await crew(empty, ["apply", "--help"])).stdout).toContain("--check");
    expect((await crew(empty, ["help", "send"])).stdout).toContain("--message-file");
  });

  it("runs, then writes the transcript with --out", async () => {
    const result = await crew(fake, ["run", "Nova", "hi", "--out", "t.md"]);
    expect(result.code).toBe(0);
    expect(result.stdout).toBe("echo: hi\n");
    expect(await readFile(join(fake.dataDir, "t.md"), "utf8")).toBe("# Nova\n\nhello\n");
    expect(fake.requests.at(-1)).toMatchObject({ method: "transcript", params: { target: "b1", kind: "bot" } });
    // The file exists now: refused before anything is sent.
    const before = fake.requests.length;
    const again = await crew(fake, ["run", "Nova", "hi", "--out", "t.md"]);
    expect(again.code).toBe(CREW_EXIT.usage);
    expect(fake.requests).toHaveLength(before);
  });

  it("exports to stdout or a file, refusing to overwrite without --force", async () => {
    const printed = await crew(fake, ["export"]);
    expect(printed.stdout).toBe("---\nkind: team\n---\n");
    expect(printed.stderr).toContain("removed 1 credential");
    expect((await crew(fake, ["export", "Nova", "--team"])).code).toBe(CREW_EXIT.usage);
    await writeFile(join(fake.dataDir, "crew.md"), "old");
    const refused = await crew(fake, ["export", "Nova", "--out", "crew.md"]);
    expect(refused.code).toBe(CREW_EXIT.usage);
    expect(refused.stderr).toContain("already exists");
    expect(await readFile(join(fake.dataDir, "crew.md"), "utf8")).toBe("old");
    const forced = await crew(fake, ["export", "Nova", "--out", "crew.md", "--force"]);
    expect(forced.code).toBe(0);
    expect(await readFile(join(fake.dataDir, "crew.md"), "utf8")).toBe("---\nkind: bot\n---\n");
  });

  it("applies a file, prints the plan, and --check exits 6 on drift", async () => {
    const plan = (action: string) => ({
      kind: "team",
      name: "T",
      mode: "apply",
      removedSecrets: 0,
      bots: [
        { source: "Nova", name: "Nova", action, modelNote: action === "unchanged" ? undefined : "Model x is not in your catalog." },
        { source: "Rex", name: "Rex", action: "unchanged" }
      ],
      channels: [{ source: "general", name: "general", action: "unchanged" }]
    });
    let action = "update";
    fake.handlers.apply = (params) =>
      params.dryRun === true ? { plan: plan(action) } : { plan: plan(action), result: { bots: [], channels: [], updated: 1, pendingSkills: 2, enabledSkills: 0 } };
    await writeFile(join(fake.dataDir, "crew.md"), "---\nkind: team\n---\n");
    const dry = await crew(fake, ["apply", "crew.md", "--dry-run"]);
    expect(dry.code).toBe(0);
    expect(dry.stdout).toBe("update bot Nova\n  note: Model x is not in your catalog.\nunchanged bot Rex\nunchanged channel general\n1 change would apply.\n");
    expect(fake.requests.at(-1)?.params).toEqual({ markdown: "---\nkind: team\n---\n", dryRun: true, enableSkills: false });
    expect((await crew(fake, ["apply", "crew.md", "--check"])).code).toBe(CREW_EXIT.busy);
    const applied = await crew(fake, ["apply", "-", "--enable-skills"], "---\nkind: team\n---\n");
    expect(applied.stdout).toContain("Applied: 0 added, 1 updated.\n2 skills wait");
    expect(fake.requests.at(-1)?.params).toMatchObject({ dryRun: false, enableSkills: true });
    action = "unchanged";
    const clean = await crew(fake, ["apply", "crew.md", "--check", "--quiet"]);
    expect(clean).toMatchObject({ code: 0, stdout: "" });
    await writeFile(join(fake.dataDir, "big.md"), "x".repeat(1024 * 1024 + 1));
    expect((await crew(fake, ["apply", "big.md"])).code).toBe(CREW_EXIT.usage);
  });

  it("exits 130 when interrupted, leaving the run in the app", async () => {
    fake.handlers.wait = () => new Promise(() => undefined);
    const controller = new AbortController();
    let stderr = "";
    const pending = runCrewCommand(["wait", "Nova", "--data-dir", fake.dataDir], { EXP_CODE_CREW_TOKEN: TOKEN }, {
      stdout: { write: () => true },
      stderr: { write: (text: string) => (stderr += text) },
      stdin: new PassThrough(),
      signal: controller.signal
    });
    setTimeout(() => controller.abort(), 50);
    expect(await pending).toBe(CREW_EXIT.interrupted);
    expect(stderr).toContain("keeps going");
    expect(fake.requests.some((request) => request.method === "stop")).toBe(false);
  });
});

describe("durations", () => {
  it("parses seconds, minutes and hours", () => {
    expect(parseCrewDuration("90s")).toBe(90_000);
    expect(parseCrewDuration("10m")).toBe(600_000);
    expect(parseCrewDuration("1h")).toBe(3_600_000);
    expect(parseCrewDuration("45")).toBe(45_000);
    expect(parseCrewDuration("1.5m")).toBe(90_000);
    expect(() => parseCrewDuration("61m")).toThrow(/at most 1h/);
    expect(parseCrewDuration("30d", 180 * 86_400_000)).toBe(30 * 86_400_000);
    expect(() => parseCrewDuration("0")).toThrow();
    expect(() => parseCrewDuration("soon")).toThrow(/not a duration/);
  });
});

describe("wiring", () => {
  it("is a known subcommand that never opens the terminal UI", () => {
    expect(SUBCOMMANDS).toContain("crew");
    expect(unknownSubcommandMessage(["crew", "list"])).toBeUndefined();
    expect(mayOpenTerminalUi(["crew", "list"], { isTTY: true }, { isTTY: true })).toBe(false);
  });
});

describe("output text", () => {
  it("uses no em or en dashes", async () => {
    const files = ["crew.ts", "crew-client.ts", "crew-mcp.ts", "crew-args.ts", "crew-access.ts", "crew-auth.ts", "crew-context.ts", "crew-doctor.ts", "crew-fleet.ts", "crew-serve.ts", "crew-mcp-tools.ts", "crew-keychain.ts"];
    const source = (await Promise.all(files.map((file) => readFile(new URL(`./${file}`, import.meta.url), "utf8")))).join("\n");
    expect(source).not.toMatch(/[\u2013\u2014]/);
  });
});

describe("fleet, keys and care", () => {
  it("pauses with --yes when several are named, deletes only with --yes in scripts, and creates bots", async () => {
    fake.handlers.hold = (params) => ({ paused: params.paused, changed: (params.targets as string[]).map((name) => ({ kind: "bot", id: name, name })), unchanged: 0 });
    expect((await crew(fake, ["bots", "pause", "Nova", "Rex"])).code).toBe(CREW_EXIT.usage);
    const paused = await crew(fake, ["bots", "pause", "Nova", "Rex", "-y"]);
    expect(paused).toMatchObject({ code: 0, stdout: "Paused Nova, Rex.\n" });
    expect(fake.requests.at(-1)).toMatchObject({ method: "hold", params: { targets: ["Nova", "Rex"], kind: "bot", paused: true } });
    expect((await crew(fake, ["bots", "delete", "Rex"])).code).toBe(CREW_EXIT.usage);
    fake.handlers["bots.delete"] = (params) => (params.dryRun === true ? { dryRun: true, wouldDelete: [{ kind: "bot", id: "b2", name: "Rex" }] } : { deleted: [{ kind: "bot", id: "b2", name: "Rex" }] });
    expect((await crew(fake, ["bots", "delete", "Rex", "--dry-run"])).stdout).toBe("Would delete Rex.\n");
    expect((await crew(fake, ["bots", "delete", "Rex", "--yes"])).stdout).toBe("Deleted Rex.\n");
    fake.handlers["bots.create"] = (params) => ({ bot: { id: "b3", name: params.name, model: params.model } });
    expect((await crew(fake, ["new-bot", "Kit", "--model", "experiential-small", "--role", "Tester"])).stdout).toBe("Created Kit on experiential-small.\n");
    fake.handlers["bots.setModel"] = refuse("busy", "Kit is working. Change its model when it is idle.");
    expect((await crew(fake, ["set-model", "Kit", "--model", "x"])).code).toBe(CREW_EXIT.busy);
    expect((await crew(fake, ["bots"])).stdout).toMatch(/^Nova\s+Researcher/);
  });

  it("logs in by pairing, saves the key owner-only, and writes created keys only to a file", async () => {
    fake.handlers.pair = (params) => ({ token: TOKEN, key: { id: "abcdefabcdef", name: params.name, scope: params.scope, origin: "paired", createdAt: 0, expiresAt: null, lastUsedAt: null } });
    const login = await crew(fake, ["login", "--name", "ci box", "--scope", "read"], "", {});
    expect(login.stdout).toContain("Signed in to Crew as ci box (read)");
    const saved = join(fake.dataDir, "home", "crew-logins.json");
    expect((await import("node:fs/promises")).stat(saved).then((info) => info.mode & 0o777)).resolves.toBe(0o600);
    expect(await readFile(saved, "utf8")).not.toContain(TOKEN);
    expect([...keychain.items.values()]).toEqual([TOKEN]);
    expect((await crew(fake, ["list"], "", {})).code).toBe(0);
    fake.handlers["tokens.create"] = () => ({ token: TOKEN, key: { id: "k1", name: "ci", scope: "control", origin: "created", createdAt: 0, expiresAt: 0, lastUsedAt: null } });
    expect((await crew(fake, ["token", "create", "ci"])).stderr).toContain("--out FILE");
    expect((await crew(fake, ["token", "create", "ci", "--out", "ci.key", "--expires", "200d"])).stderr).toContain("at most 180d");
    expect((await crew(fake, ["token", "create", "ci", "--out", "ci.key", "--expires", "30d"])).code).toBe(0);
    expect(fake.requests.at(-1)?.params).toEqual({ name: "ci", scope: "control", days: 30 });
    expect((await readFile(join(fake.dataDir, "ci.key"), "utf8")).trim()).toBe(TOKEN);
    expect((await crew(fake, ["list", "--token-file", "ci.key"], "", {})).code).toBe(0);
    fake.handlers["tokens.revokeSelf"] = () => ({ revoked: {} });
    expect((await crew(fake, ["logout"], "", {})).stdout).toBe("Forgot this computer's Crew key.\n");
    expect(keychain.items.size).toBe(0);
    expect((await crew(fake, ["list"], "", {})).code).toBe(CREW_EXIT.timeout);
  });

  it("health lists the app's scan as JSON, newest first, and says so when there is none", async () => {
    const dir = await mkdtemp(join(tmpdir(), "cw-"));
    expect((await crew(dir, ["health"])).stdout).toBe("No issues in the last scans.\n");
    await mkdir(join(dir, "crew", "health"), { recursive: true });
    const issue = { id: "retry_loop:r1:bash:abc", kind: "retry_loop", at: 1_700_000_000_000, chat: { kind: "bot", id: "b1" }, conversationId: "c1", runId: "r1", tool: "bash", count: 3 };
    await writeFile(join(dir, "crew", "health", "issues.json"), JSON.stringify([issue]));
    const run = await crew(dir, ["health", "--json"]);
    expect(run.code).toBe(0);
    expect(JSON.parse(run.stdout)).toEqual({ dataDir: dir, issues: [issue] });
    expect((await crew(dir, ["health"])).stdout).toContain("retry_loop      bot b1  bash x3");
  });

  it("checks data offline: exit 8 on a damaged roster, --fix removes what a closed app left", async () => {
    const dir = await mkdtemp(join(tmpdir(), "cw-"));
    await mkdir(join(dir, "crew", "share"), { recursive: true });
    await mkdir(join(dir, "conversations"), { recursive: true });
    await writeFile(join(dir, "conversations", "index.json"), JSON.stringify([{ id: "c1" }]));
    await writeFile(join(dir, "crew", "share", "control.json"), JSON.stringify({ protocol: 2, socket: join(dir, "x.sock"), pid: 999_999, version: "1" }));
    await writeFile(join(dir, "crew", "share", "control-token"), "x");
    await writeFile(join(dir, "crew", "roster.json"), "{not json");
    const broken = await crew(dir, ["doctor", "--data"]);
    expect(broken.code).toBe(CREW_EXIT.dataProblem);
    expect(broken.stdout).toContain("fail  roster");
    await writeFile(join(dir, "crew", "roster.json"), JSON.stringify({ version: 2, bots: [{ id: "b", name: "Nova", conversationId: "c1" }], channels: [] }));
    expect((await crew(dir, ["doctor", "--data", "--fix"])).code).toBe(0);
    expect((await crew(dir, ["doctor", "--data"])).code).toBe(0);
    // Offline backups and restore keep the roster they replace.
    await mkdir(join(dir, "crew", "backups"));
    await writeFile(join(dir, "crew", "backups", "roster-20261201-120000-000.json"), JSON.stringify({ version: 2, bots: [], channels: [] }));
    expect((await crew(dir, ["config", "backups", "--quiet"])).stdout).toBe("roster-20261201-120000-000.json\n");
    const restored = await crew(dir, ["config", "restore", "latest"]);
    expect(restored.stdout).toContain("Restored roster-20261201-120000-000.json: 0 bots");
    expect(JSON.parse(await readFile(join(dir, "crew", "roster.json"), "utf8")).bots).toEqual([]);
    expect((await crew(dir, ["config", "backups", "--quiet"])).stdout.split("\n").filter(Boolean)).toHaveLength(2);
    expect((await crew(dir, ["config", "restore", "nope"])).code).toBe(CREW_EXIT.usage);
    await rm(dir, { recursive: true, force: true });
  });

  it("serve says what it needs before starting anything", async () => {
    const dir = await mkdtemp(join(tmpdir(), "cw-"));
    const missing = await crew(dir, ["serve"], "", { EXP_CODE_DESKTOP_EXECUTABLE: join(dir, "nope") });
    expect(missing).toMatchObject({ code: CREW_EXIT.notFound });
    expect(missing.stderr).toContain("EXP_CODE_DESKTOP_EXECUTABLE");
    expect((await crew(dir, ["serve"], "", { EXP_CODE_CREW_SERVE_READY_TIMEOUT_MS: "10" })).stderr).toContain("5000 to 3600000");
    expect((await crew(fake, ["serve"])).code).toBe(CREW_EXIT.busy);
    expect((await crew(dir, ["serve"], "", { EXP_CODE_CREW_BOT_ID: "b1" })).code).toBe(CREW_EXIT.unavailable);
    await rm(dir, { recursive: true, force: true });
  });
});
