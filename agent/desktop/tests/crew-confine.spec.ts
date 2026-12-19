import { expect, test } from "@playwright/test";
import { existsSync } from "node:fs";
import { rm } from "node:fs/promises";
import { join, resolve } from "node:path";
import { idle, say, withCrew } from "./crew-chat-helpers.js";

// Real confinement needs macOS sandbox-exec; elsewhere the unit tests cover the stand-in.
test.skip(process.platform !== "darwin" || !existsSync("/usr/bin/sandbox-exec"), "needs macOS sandbox-exec");

test("Crew commands: with the setting on, a command cannot write outside the chat's folder", async () => {
  const outside = resolve(`.confine-e2e-${process.pid}.txt`);
  await rm(outside, { force: true });
  try {
    await withCrew(async (page, gateway, app) => {
      // Settings > Computer and browser > Commands, off by default.
      expect(await page.evaluate(() => window.desktop.shellConfinement())).toMatchObject({ enabled: false, available: true });
      await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
      const dialog = page.getByRole("dialog", { name: "Settings", exact: true });
      await dialog.getByRole("tab", { name: "Computer and browser", exact: true }).click();
      const toggle = dialog.getByRole("switch", { name: "Keep commands in the chat's folder" });
      await expect(toggle).not.toBeChecked();
      await toggle.check();
      await expect.poll(() => page.evaluate(() => window.desktop.shellConfinement().then((state) => state.enabled))).toBe(true);
      await page.keyboard.press("Escape");

      gateway.script([
        { calls: [{ name: "bash", arguments: { command: `echo inside > inside.txt && cat inside.txt && echo escaped > '${outside}'` } }] },
        { text: "Tried both." },
      ]);
      await say(page, "Write the two files.");
      const review = page.getByRole("region", { name: "Tool approval" });
      await expect(review).toBeVisible({ timeout: 30_000 });
      await review.getByRole("button", { name: "Allow once" }).click();
      await expect(page.getByText("Tried both.")).toBeVisible({ timeout: 30_000 });
      await idle(page);
      expect(existsSync(outside)).toBe(false);
      const sent = JSON.stringify(gateway.completions());
      expect(sent).toContain("inside");
      expect(sent).toContain("Operation not permitted");
    });
  } finally { await rm(outside, { force: true }); }
});
