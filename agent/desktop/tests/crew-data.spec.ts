import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openWorkView } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));

async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  return { app, page };
}

test("Crew data: load a CSV, query it, chart it, export it; extract typed fields", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-data-"));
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
    const team = join(root, "app", "crew", "files", "team");
    await mkdir(team, { recursive: true });
    await writeFile(join(team, "sales.csv"), "region,month,units\nNorth,2026-01,3\nSouth,2026-01,5\nNorth,2026-02,4\nSouth,2026-02,1\n");

    gateway.script([
      { calls: [{ name: "data_load", arguments: { source: "sales.csv", folder: "team" } }] },
      { calls: [{ name: "data_sql", arguments: { sql: "SELECT region, sum(units) AS units FROM sales GROUP BY region ORDER BY region" } }] },
      { calls: [{ name: "data_show", arguments: { table: "result_1", title: "Units by region", chart: { type: "bar", x: "region", y: "units" } } }] },
      { calls: [{ name: "data_export", arguments: { table: "result_1", format: "csv" } }] },
      { text: "Loaded, summed, charted and exported." },
    ]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Sum the units per region in sales.csv, chart it and export it");
    await input.press("Enter");
    await expect(page.getByText("Loaded, summed, charted and exported.")).toBeVisible({ timeout: 30_000 });
    const card = page.getByRole("region", { name: "Units by region" });
    await expect(card.getByRole("img", { name: "Units by region: bar chart of units by region" })).toBeVisible();
    expect(await card.locator("rect").count()).toBe(2);
    const workspace = await page.evaluate(async () => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      return (await window.desktop.state()).conversations.find((conversation) => conversation.id === nova.conversationId)!.workspace;
    });
    expect(await readFile(join(workspace, "exports", "result_1.csv"), "utf8")).toBe("region,units\nNorth,7\nSouth,6\n");
    const sqlResult = JSON.stringify(gateway.completions()[2]!.messages);
    expect(sqlResult).toContain("Saved as result_1: 2 rows.");

    // The Data work view lists the tables and previews one.
    await openWorkView(page, "Data");
    const tab = page.getByLabel("Data", { exact: true });
    await tab.getByRole("button", { name: /^sales/ }).click();
    await expect(page.getByRole("table", { name: "sales preview" })).toContainText("North");

    // extract: the helper model's answer (scripted) comes back as typed fields.
    gateway.script([
      { calls: [{ name: "extract", arguments: { text: "Invoice 42 from Acme, total $1,250.00, due 2026-01-31", fields: [{ name: "vendor" }, { name: "total", type: "number" }, { name: "due", type: "date" }, { name: "po", type: "string" }] } }] },
      { text: '{"vendor":"Acme","total":"$1,250.00","due":"2026-01-31","po":"unknown"}' },
      { text: "Extracted." },
    ]);
    const before = gateway.completions().length;
    await input.fill("Pull the invoice fields");
    await input.press("Enter");
    await expect(page.getByText("Extracted.", { exact: true })).toBeVisible({ timeout: 30_000 });
    const helper = gateway.completions()[before + 1]!;
    expect(helper.model).toBe("experiential-small");
    expect(helper.response_format).toEqual({ type: "json_object" });
    expect(JSON.stringify(gateway.completions()[before + 2]!.messages)).toContain('{\\"vendor\\":\\"Acme\\",\\"total\\":1250,\\"due\\":\\"2026-01-31\\",\\"po\\":\\"unknown\\"}');
    expect(errors).toEqual([]);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
