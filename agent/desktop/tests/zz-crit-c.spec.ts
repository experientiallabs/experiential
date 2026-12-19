// Throwaway critic tour, part C: classic app. Not for commit.
import { test } from "@playwright/test";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { box, burst, esc, freshRoot, gatewayUp, launch, say, setCounter, settle, shot, step } from "./zz-crit-lib.js";

test("C", async () => {
  test.setTimeout(900_000);
  setCounter(Number(process.env.CRIT_START ?? "400"));
  const root = await freshRoot();
  const project = join(root, "acme-api"); await mkdir(project); await writeFile(join(project, "README.md"), "# acme-api\n\nPayments service.\n"); await writeFile(join(project, "index.ts"), "export const port = 8080;\n");
  const gateway = await gatewayUp();
  const { app, page } = await launch("classic", root, gateway);
  try {
    await app.evaluate(({ dialog }, folder) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [folder] }); }, project);
    await step("home", () => shot(page, app, "classic-home", "Classic home (no project)", { narrow: true }));
    await step("project", async () => { await page.getByRole("button", { name: "Add project", exact: true }).first().click(); await page.waitForTimeout(800); await shot(page, app, "classic-project", "Classic project added", { narrow: true }); });
    await step("picker", async () => { await page.getByRole("button", { name: /^Choose model|^Model/ }).first().click(); await shot(page, app, "classic-model-picker", "Classic model picker"); await esc(page); });
    await step("approval", async () => {
      gateway.script([{ calls: [{ name: "write", arguments: { path: "notes.md", content: "# Notes\n" } }] }, { text: "I wrote **notes.md**.\n\n- Port is 8080\n- README describes payments" }]);
      await say(page, "Create a notes file in this folder");
      await page.getByRole("region", { name: "Tool approval" }).waitFor({ timeout: 20000 });
      await shot(page, app, "classic-approval", "Classic tool approval", { narrow: true });
      await settle(page);
      await shot(page, app, "classic-reply", "Classic reply after approval");
    });
    await step("steer", async () => {
      gateway.script([{ text: "Reading the code base, this takes a while.", delayMs: 12000 }, { text: "Steered." }, { text: "Queued done." }]);
      await say(page, "Review the whole repo");
      await page.getByRole("button", { name: "Stop", exact: true }).waitFor({ timeout: 10000 });
      await box(page).fill("Focus on the payment handler"); await box(page).press("ControlOrMeta+Enter");
      await box(page).fill("Only look at src/");
      await shot(page, app, "classic-steering", "Classic running turn with queued message and steer draft", { narrow: true });
      await settle(page);
    });
    await step("classic-error", async () => { gateway.script([{ status: 500, error: "Upstream provider timed out." }]); await say(page, "Try again"); await page.waitForTimeout(3000); await shot(page, app, "classic-error", "Classic failed turn"); });
    await step("classic-details", async () => { await page.getByRole("button", { name: "Details" }).first().click(); await shot(page, app, "classic-details", "Classic details/workspace panel"); });
    await step("classic-tabs", async () => {
      for (const t of await page.getByRole("tab").allInnerTexts()) { const n = t.trim(); if (!n) continue; await step("ct-" + n, async () => { await page.getByRole("tab", { name: n, exact: true }).first().click(); await shot(page, app, `classic-tab-${n.toLowerCase().replace(/\W+/g, "-")}`, `Classic panel tab ${n}`); }); }
    });
    await step("classic-palette", async () => { await page.keyboard.press("ControlOrMeta+K"); await page.waitForTimeout(400); await shot(page, app, "classic-palette", "Classic Cmd+K"); await esc(page); });
    await step("classic-hover", async () => { await page.getByRole("button", { name: "New conversation", exact: true }).first().hover(); await page.waitForTimeout(1000); await shot(page, app, "classic-hover", "Classic hover on New conversation"); });
    await step("classic-burst", () => burst(page, "classic-settings-open", () => app.evaluate(({ Menu }) => Menu.getApplicationMenu()!.getMenuItemById("settings")!.click())));
    await step("classic-settings", async () => {
      const dlg = page.getByRole("dialog", { name: "Settings" }); await dlg.waitFor();
      for (const t of await dlg.getByRole("tab").allInnerTexts()) { const n = t.trim(); if (!n) continue; await step("cs-" + n, async () => { await dlg.getByRole("tab", { name: n, exact: true }).click(); await shot(page, app, `classic-settings-${n.toLowerCase().replace(/\W+/g, "-")}`, `Classic Settings: ${n}`); }); }
    });
    await esc(page, 3);
  } finally {
    await app.close().catch(() => {}); await gateway.close();
  }
});
