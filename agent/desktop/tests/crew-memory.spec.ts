import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const systemOf = (body: Record<string, unknown>) => {
  const content = (body.messages as { content: unknown }[])[0]?.content;
  return typeof content === "string" ? content : JSON.stringify(content);
};

async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: [] } : { args: [resolve(".")] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  return { app, page };
}

test("Crew memory: a bot saves a fact, the next request loads it, Forget removes it, and keys are stored redacted", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-memory-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    const novaId = await page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!.id);
    const memoryFile = join(root, "app", "crew", "memory", "bots", novaId, "MEMORY.md");

    // "Remember": the bot calls memory_update without asking (it only touches Crew's own data).
    gateway.script([
      { calls: [{ name: "memory_update", arguments: { action: "add", text: "Prefers tea over coffee" } }] },
      { calls: [{ name: "memory_update", arguments: { action: "add", text: "Staging key is xpl_live_abcdef1234567890 and sk-proj-ABCDEFGHIJKLMNOPQRSTUV" } }] },
      { text: "Noted: tea, not coffee." },
    ]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Remember that I prefer tea over coffee");
    await input.press("Enter");
    await expect(page.getByText("Noted: tea, not coffee.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("region", { name: "Tool approval" })).toHaveCount(0);
    const cards = page.getByLabel("Memory", { exact: true });
    await expect(cards.first()).toContainText("Saved to memory");
    await expect(cards.first()).toContainText("Prefers tea over coffee");
    expect((await stat(memoryFile)).mode & 0o777).toBe(0o600);
    const stored = await readFile(memoryFile, "utf8");
    expect(stored).toContain("Prefers tea over coffee");
    expect(stored).not.toMatch(/xpl_live|sk-proj/);
    expect(stored).toContain("[redacted]");
    await page.screenshot({ path: testInfo.outputPath("crew-memory-card-light.png") });

    // The next request's system prompt carries MEMORY.md.
    gateway.script([{ text: "Tea it is." }]);
    await input.fill("What do I drink?");
    await input.press("Enter");
    await expect(page.getByText("Tea it is.")).toBeVisible({ timeout: 30_000 });
    expect(systemOf(gateway.completions().at(-1)!)).toContain("Prefers tea over coffee");
    expect(JSON.stringify(gateway.completions().at(-1)!.tools)).toContain("memory_update");

    // Forget in the Memory tab removes it; the following request no longer has it.
    await page.getByRole("tab", { name: "Memory", exact: true }).click();
    const notes = page.getByRole("list", { name: "Notes" });
    await expect(notes).toContainText("Prefers tea over coffee");
    await page.screenshot({ path: testInfo.outputPath("crew-memory-tab-light.png") });
    await notes.getByRole("button", { name: "Forget: Prefers tea over coffee" }).click();
    await expect(notes).not.toContainText("Prefers tea over coffee");
    expect(await readFile(memoryFile, "utf8")).not.toContain("Prefers tea over coffee");
    await expect(page.getByRole("region", { name: "Changes" })).toContainText("You removed 1 line from MEMORY.md");
    gateway.script([{ text: "I don't know yet." }]);
    await input.fill("What do I drink now?");
    await input.press("Enter");
    await expect(page.getByText("I don't know yet.")).toBeVisible({ timeout: 30_000 });
    expect(systemOf(gateway.completions().at(-1)!)).not.toContain("Prefers tea over coffee");

    // The card's Undo refuses to take back a save that was already forgotten; Undo in Changes brings it back.
    await cards.first().getByRole("button", { name: "Undo" }).click();
    await expect(cards.first()).toContainText("Later changes edited the same lines");
    await page.getByRole("region", { name: "Changes" }).getByRole("button", { name: "Undo: You removed 1 line from MEMORY.md" }).click();
    await expect(notes).toContainText("Prefers tea over coffee");
    await expect(page.getByRole("region", { name: "Changes" })).toContainText("Undid that change to MEMORY.md.");

    // Turning memory off removes the tools and the memory block from the next request.
    await page.getByRole("switch", { name: "Let Nova use memory" }).uncheck();
    await expect(page.getByText("Memory is off for Nova.", { exact: false })).toBeVisible();
    gateway.script([{ text: "Plain answer." }]);
    await input.fill("Hello again");
    await input.press("Enter");
    await expect(page.getByText("Plain answer.")).toBeVisible({ timeout: 30_000 });
    expect(systemOf(gateway.completions().at(-1)!)).not.toContain("Prefers tea over coffee");
    expect(JSON.stringify(gateway.completions().at(-1)!.tools ?? [])).not.toContain("memory_update");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
