import { _electron as electron, type ElectronApplication, type Page } from "@playwright/test";
import { createHash } from "node:crypto";
import { mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import type { FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

/** Secret values planted in the fake home; none may ever reach the app's data folder or an export. */
export const SECRETS = ["Bearer sk-live-planted-0001", "ghp_plantedplantedplantedplanted0002", "planted-env-value-0003"];
export const sha = (value: string) => createHash("sha256").update(value).digest("hex");
/** A bot app the tests describe by the hash of a neutral folder name (EXP_CODE_SETUP_TEST_BOT_APPS). */
export const TEST_BOT_APP = ".test-bot-app";

export async function put(path: string, text: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, text);
}

/** Opens Exp Desktop (classic, or Crew) on a throwaway home, signed in to the fake gateway, with its first-run screen on. */
export async function launchSetup(root: string, gateway: FakeGateway, variant: "classic" | "crew", extra: Record<string, string> = {}): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl, EXP_CODE_DESKTOP_TOUR: "off",
      EXP_CODE_SETUP_TEST_BOT_APPS: JSON.stringify([{ id: "test-bot-app", reader: "fullFolder", folders: [{ under: "home", nameSha256: sha(TEST_BOT_APP) }] }]),
      ...(variant === "crew" ? { EXP_CODE_DESKTOP_VARIANT: "crew" } : {}), ...extra },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_setup_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}

/** Answers the next native open or save dialogs with these paths (headless tests have no dialogs to click). */
export async function answerDialogs(app: ElectronApplication, answers: { open?: string; save?: string }): Promise<void> {
  await app.evaluate(({ dialog }, { open, save }) => {
    if (open) dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [open] })) as typeof dialog.showOpenDialog;
    if (save) dialog.showSaveDialog = (async () => ({ canceled: false, filePath: save })) as typeof dialog.showSaveDialog;
  }, answers);
}

/** A fake home with Claude Code's real layout: instructions with an import, two subagents, two skills, a command and servers holding secrets. */
export async function claudeCodeHome(root: string): Promise<void> {
  await put(join(root, ".claude", "CLAUDE.md"), "# Me\n\nI write TypeScript. Prefer short answers.\n\n@notes/style.md\n");
  await put(join(root, ".claude", "notes", "style.md"), "Use British spelling.\n");
  await put(join(root, ".claude", "agents", "reviewer.md"), "---\nname: reviewer\ndescription: Reviews pull requests for bugs\ntools: Read, Grep\nmodel: opus\ncolor: purple\n---\n\nYou review code carefully and list bugs first.\n");
  await put(join(root, ".claude", "agents", "team", "writer.md"), "---\nname: writer\ndescription: Writes release notes\nmodel: sonnet\n---\n\nYou write clear release notes.\n");
  await put(join(root, ".claude", "skills", "changelog", "SKILL.md"), "---\nname: changelog\ndescription: Write a changelog entry.\n---\n\nList the changes by kind.\n");
  await put(join(root, ".claude", "skills", "changelog", "template.md"), "x");
  await put(join(root, ".claude", "skills", "tidy", "SKILL.md"), "---\nname: tidy\ndescription: Tidy a file.\n---\n\nSort imports.\n");
  await put(join(root, ".claude", "commands", "ship.md"), "---\ndescription: Ship the branch\n---\n\nRun the release checklist.\n");
  await put(join(root, ".claude.json"), JSON.stringify({ projects: { "/x": { history: ["PRIVATE HISTORY"] } }, mcpServers: {
    docs: { type: "http", url: "https://docs.example.com/mcp", headers: { Authorization: SECRETS[0] } },
    tracker: { type: "stdio", command: "tracker-mcp", args: ["--token", SECRETS[1]], env: { TRACKER_KEY: SECRETS[2] } },
  } }));
}

/** Every file under a folder, as text, for "no secret anywhere" checks. */
export async function allText(folder: string): Promise<string> {
  const parts: string[] = [];
  const walk = async (dir: string) => {
    for (const entry of await readdir(dir, { withFileTypes: true }).catch(() => [])) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) await walk(path);
      else if (entry.isFile()) parts.push(await readFile(path, "latin1").catch(() => ""));
    }
  };
  await walk(folder);
  return parts.join("\n");
}

/** Saves a screenshot of the window for the design review when SETUP_SHOTS names a folder. */
export async function shot(app: ElectronApplication, page: Page, name: string): Promise<void> {
  const folder = process.env.SETUP_SHOTS;
  if (!folder) return;
  for (const theme of ["light", "dark"] as const) {
    await app.evaluate(({ nativeTheme }, value) => { nativeTheme.themeSource = value; }, theme);
    await page.emulateMedia({ colorScheme: theme });
    await page.waitForTimeout(150);
    await page.screenshot({ path: join(folder, `${name}-${theme}.png`) });
  }
  await app.evaluate(({ nativeTheme }) => { nativeTheme.themeSource = "system"; });
  await page.emulateMedia({ colorScheme: null });
}
