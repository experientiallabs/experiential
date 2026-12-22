import { _electron as electron, expect, test } from "@playwright/test";
import { mkdtemp, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { idle, launchCrew, MODELS, say, withCrew } from "./crew-chat-helpers.js";
import { openWorkspaceEntry } from "./crew-helpers.js";

const STDIO_SERVER = resolve("tests/fixtures/stdio-mcp-server.mjs");
type Message = { role: string; content: unknown };
const toolMessages = (body: Record<string, unknown>) => (body.messages as Message[]).filter((message) => message.role === "tool").map((message) => typeof message.content === "string" ? message.content : JSON.stringify(message.content));

test("Crew runtime: a 200 KB connector result reaches the model trimmed with an id, and tool_result_read returns the next page", async () => {
  test.setTimeout(180_000);
  await withCrew(async (page, gateway) => {
    // A command server, added in the Apps page and given to Nova.
    await openWorkspaceEntry(page, "Apps");
    await page.getByRole("region", { name: "Apps", exact: true }).getByRole("button", { name: "Connect an app…" }).click();
    const panel = page.getByRole("tabpanel", { name: "Connectors" });
    await panel.getByRole("button", { name: "Add custom connector" }).click();
    const form = panel.getByRole("form", { name: "Add an MCP server" });
    await form.getByRole("textbox", { name: /Paste the server's link/ }).fill(`node ${STDIO_SERVER}`);
    await expect(form.getByRole("status")).toHaveText(/^Ready to add stdio-mcp-server/);
    await form.getByRole("button", { name: "Add", exact: true }).click();
    await expect(panel.getByRole("list", { name: "Your MCP servers" }).getByRole("listitem").filter({ hasText: "stdio-mcp-server" })).toContainText("On · 6 tools", { timeout: 60_000 });
    await page.keyboard.press("Escape");
    const stdioId = await page.evaluate(async () => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      const rows = (await window.desktop.connectors()).filter((row) => row.custom && row.connectionId);
      await window.desktop.crew.setConnectors(nova.id, rows.map((row) => row.id));
      return rows.find((row) => row.name === "stdio-mcp-server")!.id;
    });
    const big = `mcp__${stdioId.replace("-", "_")}__big_result`;
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();

    gateway.script([{ calls: [{ name: big, arguments: { size: 200_000 } }] }, { text: "That was long." }]);
    await say(page, "Fetch the long result");
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("That was long.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const trimmed = toolMessages(gateway.completions().at(-1)!).at(-1)!;
    expect(trimmed.length).toBeLessThan(45_000);
    const id = /id \\?"(r-[a-f0-9]{12})\\?" and offset 40000/.exec(trimmed)?.[1];
    expect(id).toBeTruthy();

    // The next turn reads on from the offset the notice names: 16,000 characters and where to go next.
    gateway.script([{ calls: [{ name: "tool_result_read", arguments: { id, offset: 40_000 } }] }, { text: "Read the next part." }]);
    await say(page, "Read the next part");
    await expect(page.getByText("Read the next part.", { exact: true })).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const next = toolMessages(gateway.completions().at(-1)!).at(-1)!;
    expect(next).toContain("x".repeat(15_000));
    expect(next).toContain("Characters 40000 to 56000 of 200000. Next: offset 56000.");
  });
});

test("Crew runtime: a gateway error that is retried shows one retry line, then the reply", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway) => {
    gateway.script([{ status: 503, error: "upstream unavailable", headers: { "retry-after": "0" } }, { text: "Back again." }]);
    await say(page, "Hello");
    await expect(page.getByText("Back again.")).toBeVisible({ timeout: 60_000 });
    await idle(page);
    const lines = page.locator(".crew-event-line").filter({ hasText: /^Retrying \(1 of \d+\) after a gateway error$/ });
    await expect(lines).toHaveCount(1);
  });
});

test("Crew runtime: a damaged crew list at launch offers the dated copy, and restoring it shows the bots", async () => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-recovery-"));
  const gateway = await startFakeGateway([], MODELS);
  try {
    const first = await launchCrew(root, gateway);
    const crewDir = join(root, "app", "crew");
    // The roster is copied after each save that changed it (dated copies in crew/backups).
    await expect.poll(async () => (await readdir(join(crewDir, "backups")).catch(() => [])).length, { timeout: 15_000 }).toBeGreaterThan(0);
    await first.app.close();
    await writeFile(join(crewDir, "roster.json"), "{ this is not a roster");

    const saved = await holdTestCredentials(root);
    const app = await electron.launch({ chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
        EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" } });
    try {
      await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
      const page = await app.firstWindow();
      const offer = page.getByRole("alertdialog", { name: "Your crew list could not be read" });
      await expect(offer).toBeVisible({ timeout: 30_000 });
      await expect(offer).toContainText(/bots and \d+ channels can be restored/);
      await offer.getByRole("button", { name: "Restore the copy" }).click();
      await expect(page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true })).toBeVisible({ timeout: 15_000 });
      expect((await readdir(crewDir)).some((name) => name.startsWith("roster.damaged-"))).toBe(true);
    } finally { await app.close(); }
  } finally { await gateway.close(); await rm(root, { recursive: true, force: true }); }
});
