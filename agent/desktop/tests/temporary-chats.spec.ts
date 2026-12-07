import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { access, mkdtemp, readFile, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve, sep } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

test("starts project-free chats from the composer and the Chats heading in separate temporary folders", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-temp-chat-"));
  const gateway = await startFakeGateway();
  let app: ElectronApplication | undefined;
  const launch = async () => {
    const saved = await holdTestCredentials(root);
    app = await electron.launch({ chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: [] } : { args: [resolve(".")] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: root,
        ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl }
    });
    await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_test_temp_chat", baseUrl: gateway.baseUrl, savedAt: "", keyName: "test", accountEmail: "jordan@example.test" }));
    await app.evaluate(({ dialog }) => { dialog.showOpenDialog = async () => { throw new Error("Unexpected folder picker"); }; });
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection" }).click();
    await expect(page.getByText("Remote gateway connected")).toBeVisible();
    return page;
  };
  try {
    let page = await launch();
    const projects = page.getByRole("region", { name: "Projects", exact: true });
    await expect(projects.getByRole("button", { name: "Add project" })).toBeVisible();
    await expect(projects.getByRole("list")).toHaveCount(0);
    gateway.script([{ calls: [{ name: "write", arguments: { path: "note.txt", content: "hello from a temporary chat" } }] }, { text: "Saved the note." }]);
    await page.getByRole("textbox", { name: "Message" }).fill("Write a note");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByText("Saved the note.", { exact: true })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Stop" })).toHaveCount(0);
    const first = await page.evaluate(async () => (await window.desktop.state()).conversations[0]!);
    expect(first.workspace.startsWith(await realpath(root) + sep)).toBe(true);
    expect(await readFile(join(first.workspace, "note.txt"), "utf8")).toBe("hello from a temporary chat");
    const chats = page.getByRole("region", { name: "Chats", exact: true });
    const chatsToggle = chats.getByRole("button", { name: "Chats", exact: true });
    const projectsToggle = projects.getByRole("button", { name: "Projects", exact: true });
    const list = chats.getByRole("list", { name: "Chats without a project" });
    await expect(list).toBeVisible();
    await chatsToggle.press("Space");
    await expect(chatsToggle).toHaveAttribute("aria-expanded", "false");
    await expect(list).toBeHidden();
    await expect(page.getByText("Saved the note.", { exact: true })).toBeVisible();
    await expect(projectsToggle).toHaveAttribute("aria-expanded", "true");
    await projectsToggle.click();
    await chats.getByRole("button", { name: "New chat in a temporary folder" }).click();
    await expect(chatsToggle).toHaveAttribute("aria-expanded", "true");
    await expect(projectsToggle).toHaveAttribute("aria-expanded", "false");
    const newChat = list.getByRole("button", { name: "New conversation", exact: true });
    await expect(newChat).toHaveAttribute("aria-current", "page");
    const next = await page.evaluate(() => window.desktop.state());
    expect(next.projects).toEqual([]);
    const second = next.conversations.find((thread) => thread.id !== first.id)!;
    expect(second.workspace).not.toBe(first.workspace);
    await expect(access(join(second.workspace, "note.txt"))).rejects.toMatchObject({ code: "ENOENT" });
    await expect(page.locator("main > header")).not.toContainText("Temporary folder");
    await expect(page.getByText("This chat has its own temporary folder.", { exact: false })).toBeVisible();
    const firstChat = list.getByRole("button", { name: "Write a note", exact: true });
    await firstChat.click();
    await expect(firstChat).toHaveAttribute("aria-current", "page");
    await expect(newChat).not.toHaveAttribute("aria-current", "page");
    await app!.close(); app = undefined;
    page = await launch();
    await page.getByRole("button", { name: "Write a note", exact: true }).click();
    await expect(page.getByText("Saved the note.", { exact: true })).toBeVisible();
    expect(await readFile(join(first.workspace, "note.txt"), "utf8")).toBe("hello from a temporary chat");
  } finally { await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); }
});
