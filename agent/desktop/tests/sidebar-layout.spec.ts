import { _electron as electron, expect, test, type ElectronApplication, type Locator, type Page } from "@playwright/test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, installTestEncryption } from "./credentials.js";

async function dragTo(page: Page, divider: Locator, x: number) {
  const box = await divider.boundingBox();
  if (!box) throw new Error("Sidebar divider is hidden");
  const y = box.y + box.height / 2;
  await page.mouse.move(box.x + box.width / 2, y);
  await page.mouse.down();
  await page.mouse.move(x, y, { steps: 12 });
  await page.mouse.up();
}

test("resizes, collapses, and restores both sidebars without losing the draft", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-sidebars-"));
  const gateway = await startFakeGateway();
  let application: ElectronApplication | undefined;
  try {
    const workspace = join(root, "Field notes");
    await mkdir(workspace);
    application = await electron.launch({
      chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: {
        PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
        ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}),
        ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      },
    });
    await installTestEncryption(application, root, encryptTestCredentials({
      hostedKey: "xpl_test_sidebars", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test",
    }));
    await application.evaluate(({ dialog }, folder) => {
      dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [folder] });
    }, workspace);
    const page = await application.firstWindow();
    await page.getByRole("button", { name: "Refresh connection" }).click();
    await expect(page.getByTitle("Remote gateway connected", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Add project" }).click();
    const projectChats = page.getByRole("list", { name: "Conversations in Field notes", exact: true });
    await expect(projectChats.getByRole("button", { name: "New conversation", exact: true })).toHaveAttribute("aria-current", "page");
    const left = page.getByRole("separator", { name: "Conversations" });
    const right = page.getByRole("separator", { name: "Workspace" });
    const navigation = page.getByRole("complementary", { name: "Conversations" });
    const workspacePanel = page.getByRole("complementary", { name: "Workspace" });
    const draft = page.getByRole("textbox", { name: "Message" });
    gateway.script([{ calls: [{ name: "write", arguments: { path: "notes.md", content: "# Field notes\n" } }] }, { text: "Created notes.md in your project." }]);
    await draft.fill("Start a field notes document");
    await draft.press("Enter");
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("Created notes.md in your project.", { exact: true })).toBeVisible();
    // A file the agent changed brings the Files tab forward.
    await expect(workspacePanel.getByRole("tab", { name: "Files" })).toHaveAttribute("aria-selected", "true");
    const note = workspacePanel.getByRole("button", { name: "notes.md" });
    await expect(note).toBeVisible();
    await draft.fill("Summarize my field notes");
    const viewport = await page.evaluate(() => window.innerWidth);
    await dragTo(page, left, 290);
    await expect(navigation).toHaveCSS("width", "290px");
    await dragTo(page, right, viewport - 275);
    await expect(workspacePanel).toHaveCSS("width", "275px");
    await expect(navigation).toHaveCSS("width", "290px");
    await page.screenshot({ path: testInfo.outputPath("sidebars-expanded.png") });

    await dragTo(page, left, 2);
    await expect(navigation).toBeHidden();
    await expect(workspacePanel).toHaveCSS("width", "275px");
    await dragTo(page, right, viewport - 2);
    await expect(workspacePanel).toBeHidden();
    await expect(draft).toHaveValue("Summarize my field notes");
    await page.screenshot({ path: testInfo.outputPath("sidebars-collapsed.png") });
    await page.getByRole("button", { name: "Show conversations" }).click();
    await page.getByRole("button", { name: "Show workspace" }).click();
    await expect(navigation).toHaveCSS("width", "290px");
    await expect(workspacePanel).toHaveCSS("width", "275px");
    await expect(projectChats.getByRole("button", { name: "Start a field notes document", exact: true })).toHaveAttribute("aria-current", "page");

    await left.press("ArrowLeft");
    await expect(navigation).toHaveCSS("width", "274px");
    await right.press("ArrowLeft");
    await expect(workspacePanel).toHaveCSS("width", "291px");
    await right.press("Home");
    const showWorkspace = page.getByRole("button", { name: "Show workspace" });
    await expect(showWorkspace).toBeFocused();
    await showWorkspace.press("Enter");
    await expect(workspacePanel).toHaveCSS("width", "291px");
    await expect(note).toBeVisible();

    await application.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setContentSize(780, 620));
    await expect.poll(() => page.evaluate(() => window.innerWidth)).toBe(780);
    // Both panels step aside in a narrow window; reopening one keeps it open there.
    await expect(navigation).toBeHidden();
    await expect(workspacePanel).toBeHidden();
    await page.getByRole("button", { name: "Show conversations" }).click();
    await page.getByRole("button", { name: "Show workspace" }).click();
    await expect(navigation).toBeVisible();
    await expect(workspacePanel).toBeVisible();
    const panelWidth = (panel: Locator) => panel.evaluate((element) => element.getBoundingClientRect().width);
    const chatWidth = async () => 780 - await panelWidth(navigation) - await panelWidth(workspacePanel);
    await expect.poll(chatWidth).toBeGreaterThanOrEqual(360);
    // Panels slide open (150ms) and the second one gives way once the first has its width; measure once both hold still.
    const widths = async () => `${await panelWidth(navigation)}/${await panelWidth(workspacePanel)}`;
    let previous = "";
    // A panel still sliding carries data-sliding; a slow machine can sample the same early width twice.
    const sliding = () => page.locator("aside[data-sliding]").count();
    await expect.poll(async () => { const now = await widths(); const steady = now === previous && await sliding() === 0; previous = now; return steady; }, { intervals: [250] }).toBe(true);
    const otherWidth = await panelWidth(workspacePanel);
    await dragTo(page, left, 750);
    await expect.poll(() => panelWidth(workspacePanel)).toBe(otherWidth);
    await expect.poll(chatWidth).toBeGreaterThanOrEqual(360);
    await page.getByRole("button", { name: "Hide conversations" }).click();
    await page.getByRole("button", { name: "Hide workspace" }).click();
    await expect(navigation).toBeHidden();
    await expect(workspacePanel).toBeHidden();
    await expect(draft).toHaveValue("Summarize my field notes");
  } finally {
    await application?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
