import { expect, test, type ElectronApplication } from "@playwright/test";
import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { MODELS } from "./crew-helpers.js";
import { invoke, launchAuto, sidebar } from "./crew-auto-helpers.js";

test.setTimeout(240_000);
const CLI = resolve("../dist/cli.js");

function cli(root: string, args: string[]): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((done) => {
    execFile(process.execPath, [CLI, "crew", ...args], { env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_CREW_KEYCHAIN: "off" }, timeout: 90_000 },
      (error, stdout, stderr) => done({ code: error ? (typeof error.code === "number" ? error.code : 1) : 0, stdout, stderr }));
  });
}
/** The pairing question is a native sheet: allow it. */
const allowPairing = (app: ElectronApplication) => app.evaluate(({ dialog }) => {
  dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as unknown as typeof dialog.showMessageBox;
});

test("Crew control: --task new with --title starts a named conversation, --task current goes on in it, --team pauses one team, send-channel refuses a bot, and a turned-off Bot API answers 403 (GP-41)", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-control-more-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchAuto(root, gateway);
    app = launched.app;
    const page = launched.page;
    await page.getByRole("button", { name: "Create this crew" }).click();
    await expect(sidebar(page).getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
    await allowPairing(app);
    expect(await cli(root, ["login", "--name", "tests"])).toMatchObject({ code: 0 });

    // A new conversation named Plan, then a second message into the same one.
    gateway.script([{ text: "First answer." }]);
    const first = await cli(root, ["send", "Nova", "a", "--task", "new", "--title", "Plan", "--wait", "--json"]);
    expect(first.code).toBe(0);
    const conversationId = (JSON.parse(first.stdout) as { conversationId: string }).conversationId;
    gateway.script([{ text: "Second answer." }]);
    const second = await cli(root, ["send", "Nova", "b", "--task", "current", "--wait", "--json"]);
    expect(second.code).toBe(0);
    expect((JSON.parse(second.stdout) as { conversationId: string }).conversationId).toBe(conversationId);
    const threads = JSON.parse((await cli(root, ["threads", "Nova", "--json"])).stdout) as { threads: { id: string; title: string; runs: number }[] };
    expect(threads.threads).toHaveLength(2);
    expect(threads.threads.find((thread) => thread.id === conversationId)).toMatchObject({ title: "Plan", runs: 2 });
    // The app lists it under Nova as Plan.
    await sidebar(page).getByRole("button", { name: "Show threads of Nova" }).click();
    await expect(sidebar(page).getByRole("button", { name: /^Plan\b/ }).first()).toBeVisible();

    // --team pauses exactly the channel's lead and members.
    const roster = await page.evaluate(() => window.desktop.crew.roster());
    const team = roster.channels.find((channel) => channel.name === "Launch team")!;
    const members = new Set([team.leadId, ...team.memberIds]);
    expect((await cli(root, ["bots", "pause", "--team", "Launch team", "--yes"])).code).toBe(0);
    const listed = JSON.parse((await cli(root, ["list", "--json"])).stdout) as { bots: { id: string; paused: boolean }[] };
    expect(listed.bots.filter((bot) => bot.paused).map((bot) => bot.id).sort()).toEqual([...members].sort());
    expect((await cli(root, ["bots", "resume", "--team", "Launch team"])).code).toBe(0);

    // send-channel names a channel; a bot's name is not found.
    expect((await cli(root, ["send-channel", "Nova", "hi"])).code).toBe(7);

    // The Bot API turned off answers 403 to the old key.
    const nova = roster.bots.find((bot) => bot.name === "Nova")!;
    const wren = roster.bots.find((bot) => bot.name !== "Nova")!;
    const minted = await invoke<{ key: string; url: string }>(page, "botapi", "setEnabled", nova.id, true);
    // Another bot keeps the listener up after Nova's API is off.
    await invoke(page, "botapi", "setEnabled", wren.id, true);
    await invoke(page, "botapi", "setEnabled", nova.id, false);
    const response = await fetch(minted.url, { method: "POST", headers: { authorization: `Bearer ${minted.key}`, "content-type": "application/json" }, body: JSON.stringify({ text: "hi" }) });
    expect(response.status).toBe(403);
    expect(await response.json()).toEqual({ error: "The Bot API is off for this bot." });
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }).catch(() => {});
  }
});

test("Crew control: threads archive/unarchive/clear, job RUN, events --job, results --root and apply --wait-idle (GP-41)", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-control-jobs-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchAuto(root, gateway);
    app = launched.app;
    const page = launched.page;
    await page.getByRole("button", { name: "Create this crew" }).click();
    await expect(sidebar(page).getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
    await allowPairing(app);
    expect(await cli(root, ["login", "--name", "tests"])).toMatchObject({ code: 0 });

    // A run that writes a report: read back as a job, its events, and only its folder's files.
    gateway.script([{ calls: [{ name: "write", arguments: { path: "reports/week.md", content: "# Week" } }] }, { calls: [{ name: "write", arguments: { path: "scratch.txt", content: "x" } }] }, { text: "Report written." }]);
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    const sent = JSON.parse((await cli(root, ["send", "Nova", "write the report", "--json"])).stdout) as { runId: string; conversationId: string };
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    expect((await cli(root, ["wait", "Nova", "--run", sent.runId])).code).not.toBe(4);
    await expect.poll(async () => (JSON.parse((await cli(root, ["job", sent.runId, "--json"])).stdout) as { status: string }).status, { timeout: 60_000 }).toBe("complete");
    const job = JSON.parse((await cli(root, ["job", sent.runId, "--json"])).stdout) as { target: { name: string }; conversationId: string; reply: string };
    expect(job).toMatchObject({ target: { name: "Nova" }, conversationId: sent.conversationId, reply: "Report written." });
    expect((await cli(root, ["job", "no-such-run"])).code).toBe(7);
    const events = await cli(root, ["events", "--job", sent.runId, "--since", "0", "--until-settled", "--jsonl"]);
    const kinds = events.stdout.trim().split("\n").map((line) => JSON.parse(line) as { kind: string; runId?: string }).filter((event) => event.kind !== "resumed");
    expect(kinds.length).toBeGreaterThan(0);
    expect(kinds.every((event) => event.runId === sent.runId)).toBe(true);
    const out = join(root, "out");
    expect((await cli(root, ["results", "Nova", "--out", out])).code).toBe(0);
    // The thread's working folder is Nova's: only reports/ comes with --root.
    const rooted = join(root, "rooted");
    expect((await cli(root, ["results", "Nova", "--out", rooted, "--root", "reports"])).code).toBe(0);
    expect(await readFile(join(rooted, "files", "reports", "week.md"), "utf8")).toBe("# Week");
    await expect(readFile(join(rooted, "files", "scratch.txt"), "utf8")).rejects.toThrow();
    expect((await cli(root, ["results", "Nova", "--out", join(root, "bad"), "--root", "../etc"])).code).toBe(2);

    // Archive and restore a thread; clear deletes archived threads only.
    gateway.script([{ text: "A side thread." }]);
    const side = JSON.parse((await cli(root, ["send", "Nova", "start a side thread", "--task", "new", "--title", "Side", "--wait", "--json"])).stdout) as { conversationId: string };
    sent.conversationId = side.conversationId;
    expect((await cli(root, ["threads", "archive", "Nova", sent.conversationId])).code).toBe(0);
    let listed = JSON.parse((await cli(root, ["threads", "Nova", "--json"])).stdout) as { threads: { id: string; archived: boolean }[] };
    expect(listed.threads.find((thread) => thread.id === sent.conversationId)?.archived).toBe(true);
    expect((await cli(root, ["threads", "unarchive", "Nova", sent.conversationId])).code).toBe(0);
    expect((await cli(root, ["threads", "archive", "Nova", sent.conversationId])).code).toBe(0);
    expect((await cli(root, ["threads", "clear", "Nova"])).code).toBe(2);
    expect((await cli(root, ["threads", "clear", "Nova", "--yes"])).code).toBe(0);
    listed = JSON.parse((await cli(root, ["threads", "Nova", "--json"])).stdout) as { threads: { id: string; archived: boolean }[] };
    expect(listed.threads.map((thread) => thread.id)).not.toContain(sent.conversationId);
    expect(listed.threads).toHaveLength(1);

    // apply --wait-idle waits for a working bot to finish, then applies.
    const crewFile = join(root, "solo.crew.md");
    await writeFile(crewFile, ["---", "format: exp-crew", "version: 1", "kind: bot", "name: Quill", "bots:", "  - name: Quill", "    color: blue", "---", ""].join("\n"));
    gateway.script([{ text: "Done thinking.", delayMs: 4000 }]);
    expect((await cli(root, ["send", "Nova", "think a while"])).code).toBe(0);
    const started = Date.now();
    const applied = await cli(root, ["apply", crewFile, "--wait-idle", "60s"]);
    expect(applied.code).toBe(0);
    expect(Date.now() - started).toBeGreaterThan(1500);
    expect((await page.evaluate(() => window.desktop.crew.roster())).bots.some((bot) => bot.name === "Quill")).toBe(true);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }).catch(() => {});
  }
});
