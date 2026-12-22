import { _electron as electron, expect, type ElectronApplication, type Page } from "@playwright/test";
import { readdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import type { FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

export const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));

/** Opens Crew with a throwaway home and data folder, signed in to the fake gateway. */
export async function launchCrew(root: string, gateway: FakeGateway, ready: (page: Page) => Promise<void>): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await ready(page);
  return { app, page };
}

/** Creates the starter crew (Nova, Orin, Wren and the Launch team channel). */
export async function starterCrew(page: Page): Promise<void> {
  await page.getByRole("button", { name: "Create this crew" }).click();
  await expect(page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
}

/** The roster file of a Crew data folder. */
export async function rosterPath(root: string): Promise<string> {
  const walk = async (dir: string): Promise<string | null> => {
    for (const entry of await readdir(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) { const found = await walk(path); if (found) return found; }
      else if (entry.name === "roster.json" && dir.endsWith("crew")) return path;
    }
    return null;
  };
  const found = await walk(join(root, "app"));
  if (!found) throw new Error("No Crew roster under the data folder.");
  return found;
}

/** Opens a page of the Workspace (Board, Files, Meeting notes, Automations, ...) from the sidebar's Workspace row. */
export async function openWorkspaceEntry(page: Page, name: string): Promise<void> {
  const entry = page.getByRole("region", { name: "Workspace" }).getByRole("button", { name, exact: true });
  // Right after launch the window may still restore the last chat, which leaves a Workspace opened a moment
  // before it; open it again until the entry stays.
  for (let attempt = 0; attempt < 3; attempt++) {
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Workspace", exact: true }).click();
    if (await entry.waitFor({ timeout: 3_000 }).then(() => true, () => false)) break;
  }
  await entry.click();
}

/** Chooses an item of the sidebar's one "+" menu (New bot, New channel, New department, Import...). */
export async function newFromMenu(page: Page, item: string): Promise<void> {
  await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "New", exact: true }).click();
  await page.getByRole("menuitem", { name: item, exact: true }).click();
}

/** Runs a command palette (Cmd+K) command by its exact row text. */
export async function runPaletteCommand(page: Page, label: string): Promise<void> {
  await page.keyboard.press("ControlOrMeta+K");
  const palette = page.getByRole("dialog", { name: "Command palette" });
  await palette.getByRole("combobox").fill(label);
  await palette.getByRole("option", { name: label, exact: true }).click();
}
