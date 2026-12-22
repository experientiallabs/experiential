import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { isRosterSlice, localBotAppSources, mapSchedule, type LocalBotAppEntry } from "./local-bot-apps.js";
import type { Machine } from "./source.js";

const FOLDER = ".test-bot-app";
const ROSTER_APP = "Test Roster App";
const sha = (value: string) => createHash("sha256").update(value).digest("hex");
const REGISTRY: LocalBotAppEntry[] = [
  { id: "bot-app-1", reader: "fullFolder", folders: [{ under: "home", nameSha256: sha(FOLDER) }, { under: "home", nameSha256: sha(".test-bot-app-old") }] },
  { id: "bot-app-2", reader: "rosterCache", folders: [{ under: "appSupport", nameSha256: sha(ROSTER_APP) }] },
];
const SECRET = "sk-ant-abcdefghijklmnopqrstuvwxyz0123";
const CONFIG_MARKER = "config-value-never-read-7731";

let home: string;
let machine: Machine;
const write = (path: string, body: string) => { mkdirSync(dirname(join(home, path)), { recursive: true }); writeFileSync(join(home, path), body); };
const json = (path: string, value: unknown) => write(path, JSON.stringify(value));
const [full, roster] = localBotAppSources(REGISTRY);
const skill = (name: string, body = "Do the thing.") => `---\nname: ${name}\ndescription: ${name} skill\n---\n${body}\n`;

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "local-bot-apps-"));
  machine = { home, platform: "darwin", env: {} };
});
afterEach(() => rmSync(home, { recursive: true, force: true }));

function fullFixture(root = FOLDER) {
  json(`${root}/bots.json`, [
    { id: "b1", name: "Ada", title: "Researcher", description: "Finds things", soul: `Be careful. Key: ${SECRET}`, color: "blue",
      modelSelection: { instanceId: "x", model: "claude-sonnet-4" }, assignedSkills: ["shared-one"] },
    { id: "b2", name: "Bo", title: "", description: "Writes drafts\nand more", color: "chrome", modelSelection: { instanceId: "x", model: "not a model!" } },
    { id: "b3", name: "Far", home: { place: "p", placeName: "Other", botId: "z" } },
  ]);
  write(`${root}/config.json`, JSON.stringify({ anthropic: { key: CONFIG_MARKER }, apiKey: CONFIG_MARKER }));
  write(`${root}/workspaces/b1/MEMORY.md`, "# Memory\n\nLikes tea.");
  write(`${root}/workspaces/b1/memory/projects.md`, "Project notes");
  write(`${root}/workspaces/b1/memory/log/2026-01-01.md`, "daily log");
  write(`${root}/workspaces/b1/memory/threads/t.md`, "thread");
  write(`${root}/workspaces/b1/skills/own-skill/SKILL.md`, skill("own-skill"));
  write(`${root}/workspaces/b1/skills/own-skill/helper.py`, "print(1)");
  write(`${root}/workspaces/b1/skills/own-skill/data.txt`, "x");
  write(`${root}/skills-library/skills/shared-one/SKILL.md`, skill("shared-one"));
  json(`${root}/groups.json`, [
    { id: "g1", name: "Team", memberIds: ["b1", "b2", "gone"], defaultResponder: { kind: "member", botId: "b2" }, bulletin: "Ship it" },
    { id: "g2", name: "Lost", memberIds: ["gone"], defaultResponder: { kind: "everyone" }, bulletin: "" },
    { id: "g3", name: "dm", memberIds: ["b1", "b2"], defaultResponder: { kind: "mentions" }, bulletin: "", dm: true },
  ]);
  json(`${root}/routines.json`, { routines: [
    { id: "r1", name: "Morning", prompt: "Check mail", botId: "b1", schedule: { type: "daily", time: "08:00", weekdays: [1, 2, 3, 4, 5] } },
    { id: "r2", name: "Hourly", prompt: "Ping", botId: "b2", schedule: { type: "interval", everyMinutes: 60, anchorAt: 1000 } },
    { id: "r3", name: "On event", prompt: "React", botId: "b1", schedule: { type: "event" } },
    { id: "r4", name: "Cron", prompt: "Weekly report", botId: "b1", schedule: { type: "cron", expression: "0 9 * * 1", timeZone: "Europe/Paris" } },
    { id: "r5", name: "Orphan", prompt: "x", botId: "nobody", schedule: { type: "daily", time: "08:00", weekdays: [] } },
  ] });
}

const base32 = (text: string) => {
  const alphabet = "abcdefghijklmnopqrstuvwxyz234567";
  let bits = "";
  for (const byte of Buffer.from(text)) bits += byte.toString(2).padStart(8, "0");
  let out = "";
  for (let at = 0; at < bits.length; at += 5) out += alphabet[parseInt(bits.slice(at, at + 5).padEnd(5, "0"), 2)];
  return out;
};
const sliceFile = (kind: string) => `${base32(`sand.client.slice.account.acct%2E1.${kind}`)}.blob`;

describe("bot app registry", () => {
  it("finds a folder by the hash of its name under home", async () => {
    fullFixture();
    const found = await full!.detect(machine);
    expect(found).toMatchObject({ id: "botApp:bot-app-1", source: { kind: "botApp", app: "bot-app-1", label: "" }, botNames: ["Ada", "Bo"] });
    expect(found!.counts).toMatchObject({ bots: 2, skills: 2, memory: 1, automations: 4 });
  });

  it("finds the older folder name too, and nothing when neither is here", async () => {
    expect(await full!.detect(machine)).toBeNull();
    expect(await full!.read(machine)).toBeNull();
    fullFixture(".test-bot-app-old");
    expect((await full!.read(machine))!.bots.map((bot) => bot.name)).toEqual(["Ada", "Bo"]);
  });

  it("reads bots, memory, skills, rooms and routines", async () => {
    fullFixture();
    const bundle = (await full!.read(machine))!;
    const [ada, bo] = bundle.bots;
    expect(ada).toMatchObject({ name: "Ada", role: "Researcher", color: "blue", sourceModel: "claude-sonnet-4", connectors: [] });
    expect(ada!.model).toBeUndefined();
    expect(ada!.memory).toEqual({ main: "# Memory\n\nLikes tea.", topics: [{ name: "projects", text: "Project notes" }] });
    expect(bo).toMatchObject({ name: "Bo", role: "Writes drafts", personality: "Writes drafts\nand more" });
    expect(bo!.color).toBeUndefined();
    expect(bo!.sourceModel).toBeUndefined();
    expect(bundle.skills).toEqual([
      expect.objectContaining({ draft: expect.objectContaining({ name: "own-skill" }), leftOut: 2, bot: "Ada" }),
      expect.objectContaining({ draft: expect.objectContaining({ name: "shared-one" }), leftOut: 0 }),
    ]);
    expect(bundle.skills[1]!.bot).toBeUndefined();
    expect(bundle.channels).toEqual([{ name: "Team", lead: "Bo", members: ["Ada"], responder: "lead", instructions: "Ship it" }]);
    expect(bundle.automations).toEqual([
      { name: "Morning", bot: "Ada", instructions: "Check mail", schedule: { kind: "weekdays", time: "08:00" } },
      { name: "Hourly", bot: "Bo", instructions: "Ping", schedule: { kind: "interval", everyMinutes: 60, startAt: 1000 } },
      { name: "On event", bot: "Ada", instructions: "React" },
      { name: "Cron", bot: "Ada", instructions: "Weekly report", schedule: { kind: "cron", expression: "0 9 * * 1" }, timeZone: "Europe/Paris" },
    ]);
  });

  it("scrubs and counts a secret, and never reads the settings file", async () => {
    fullFixture();
    const bundle = (await full!.read(machine))!;
    expect(bundle.bots[0]!.personality).not.toContain(SECRET);
    expect(bundle.secretsLeftOut).toBe(1);
    const all = JSON.stringify(bundle);
    expect(all).not.toContain(SECRET);
    expect(all).not.toContain(CONFIG_MARKER);
    expect(all).not.toContain("daily log");
    expect(all).not.toContain("thread");
  });

  it("refuses a linked data folder, a linked file and a linked skill folder", async () => {
    const elsewhere = mkdtempSync(join(tmpdir(), "local-bot-apps-out-"));
    try {
      fullFixture("real");
      symlinkSync(join(home, "real"), join(home, FOLDER));
      expect(await full!.read(machine)).toBeNull();
      rmSync(join(home, FOLDER));
      mkdirSync(join(home, FOLDER, "skills-library", "skills"), { recursive: true });
      writeFileSync(join(elsewhere, "bots.json"), JSON.stringify([{ id: "b1", name: "Linked" }]));
      symlinkSync(join(elsewhere, "bots.json"), join(home, FOLDER, "bots.json"));
      mkdirSync(join(elsewhere, "linked-skill"));
      writeFileSync(join(elsewhere, "linked-skill", "SKILL.md"), skill("linked-skill"));
      symlinkSync(join(elsewhere, "linked-skill"), join(home, FOLDER, "skills-library", "skills", "linked-skill"));
      const bundle = (await full!.read(machine))!;
      expect(bundle.bots).toEqual([]);
      expect(bundle.skills).toEqual([]);
    } finally { rmSync(elsewhere, { recursive: true, force: true }); }
  });

  it("survives malformed files and skips a file over its cap", async () => {
    write(`${FOLDER}/bots.json`, "[{not json");
    write(`${FOLDER}/groups.json`, "{");
    write(`${FOLDER}/routines.json`, "null");
    expect(await full!.read(machine)).toMatchObject({ bots: [], channels: [], automations: [] });
    expect(await full!.detect(machine)).toBeNull();
    json(`${FOLDER}/bots.json`, [{ id: "b1", name: "Ada" }, "junk", { id: "../x", name: "Odd" }]);
    write(`${FOLDER}/workspaces/b1/MEMORY.md`, "x".repeat(70_000));
    write(`${FOLDER}/workspaces/b1/memory/big.md`, "y".repeat(40_000));
    write(`${FOLDER}/workspaces/b1/memory/small.md`, "kept");
    const bundle = (await full!.read(machine))!;
    expect(bundle.bots.map((bot) => bot.name)).toEqual(["Ada", "Odd"]);
    expect(bundle.bots[0]!.memory).toEqual({ main: "", topics: [{ name: "small", text: "kept" }] });
  });

  it("leaves a fresh memory template out", async () => {
    json(`${FOLDER}/bots.json`, [{ id: "b1", name: "Ada" }]);
    write(`${FOLDER}/workspaces/b1/MEMORY.md`, "# Memory\n\nShort notes.\nLonger notes go in memory/<topic>.md.\n");
    expect((await full!.read(machine))!.bots[0]!.memory).toBeUndefined();
  });

  it("maps schedules it can say and leaves the rest unscheduled", () => {
    expect(mapSchedule({ type: "daily", time: "07:30", weekdays: [0, 1, 2, 3, 4, 5, 6] })).toEqual({ schedule: { kind: "daily", time: "07:30" } });
    expect(mapSchedule({ type: "daily", time: "07:30", weekdays: [6, 0] })).toEqual({ schedule: { kind: "weekly", time: "07:30", days: [0, 6] } });
    expect(mapSchedule({ type: "interval", everyMinutes: 30, anchorAt: 5, window: { start: "09:00", end: "17:00" } })).toBeNull();
    expect(mapSchedule({ type: "once", at: 5 })).toBeNull();
    expect(mapSchedule({ type: "cron", expression: "* *" })).toBeNull();
    expect(mapSchedule("daily")).toBeNull();
  });
});

describe("roster cache", () => {
  const cache = (root: string) => `${root}/${ROSTER_APP}/sand-client-persistence`;

  it("recognizes only the roster slice", () => {
    expect(isRosterSlice(sliceFile("roster.last-roster"))).toBe(true);
    expect(isRosterSlice(sliceFile("transcript.replicas.x"))).toBe(false);
    expect(isRosterSlice("not-base32!.blob")).toBe(false);
  });

  it("returns names only and asks each bot", async () => {
    const dir = cache("Library/Application Support");
    json(`${dir}/${sliceFile("roster.last-roster")}`, { value: { rows: [
      { id: "1", name: " Nova " }, { id: "2", name: "Team", isGroup: true }, { id: "3", name: `Key ${SECRET}` }, { id: "4", name: "n".repeat(500) }, { id: "5" },
    ] } });
    json(`${dir}/${sliceFile("transcript.replicas.1")}`, { value: { rows: [{ name: "ChatOnly" }] } });
    write(`${ROSTER_APP}-secrets.json`, CONFIG_MARKER);
    const found = (await roster!.detect(machine))!;
    expect(found.askEachBot).toBe(true);
    expect(found.botNames).toEqual(["Nova", "Key [secret removed]", "n".repeat(200)]);
    expect(found.counts.bots).toBe(3);
    expect(found.source).toEqual({ kind: "botApp", app: "bot-app-2", label: "" });
    const bundle = (await roster!.read(machine))!;
    expect(bundle.bots).toEqual([]);
    expect(bundle.notes).toEqual([{ key: "setup.note.askEachBot" }]);
    expect(JSON.stringify(bundle)).not.toContain("ChatOnly");
  });

  it("looks in ~/.config on linux and in AppData/Roaming", async () => {
    json(`${cache(".config")}/${sliceFile("roster.last-roster")}`, { value: { rows: [{ name: "Linux bot" }] } });
    expect((await roster!.detect({ ...machine, platform: "linux" }))!.botNames).toEqual(["Linux bot"]);
    expect(await roster!.detect(machine)).toBeNull();
    json(`${cache("AppData/Roaming")}/${sliceFile("roster.last-roster")}`, { value: { rows: [{ name: "Roaming bot" }] } });
    expect((await roster!.detect(machine))!.botNames).toEqual(["Roaming bot"]);
  });

  it("answers nothing for a missing, malformed or linked cache", async () => {
    expect(await roster!.detect(machine)).toBeNull();
    expect(await roster!.read(machine)).toBeNull();
    const dir = cache("Library/Application Support");
    write(`${dir}/${sliceFile("roster.last-roster")}`, "{broken");
    expect(await roster!.detect(machine)).toBeNull();
    expect(await roster!.read(machine)).not.toBeNull();
    rmSync(join(home, "Library"), { recursive: true });
    const elsewhere = mkdtempSync(join(tmpdir(), "local-bot-apps-out-"));
    try {
      mkdirSync(join(elsewhere, "sand-client-persistence"));
      writeFileSync(join(elsewhere, "sand-client-persistence", sliceFile("roster.last-roster")), JSON.stringify({ value: { rows: [{ name: "X" }] } }));
      mkdirSync(join(home, "Library", "Application Support"), { recursive: true });
      symlinkSync(elsewhere, join(home, "Library", "Application Support", ROSTER_APP));
      expect(await roster!.detect(machine)).toBeNull();
    } finally { rmSync(elsewhere, { recursive: true, force: true }); }
  });
});
