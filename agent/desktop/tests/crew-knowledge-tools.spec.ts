import { expect, test, type Page } from "@playwright/test";
import { lstat, readFile, symlink, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { botNamed, idle, row, send, toolMessages, withCrew } from "./crew-knowledge-helpers.js";

/** The folder a bot's own chat works in. */
async function folderOf(page: Page, name: string): Promise<string> {
  const bot = await botNamed(page, name);
  return page.evaluate(async (id) => (await window.desktop.state()).conversations.find((entry) => entry.id === id)!.workspace, bot.conversationId);
}

test("a bot lists and reads its own folder without asking; a read outside it still asks", async () => {
  await withCrew(async ({ page, gateway }) => {
    await row(page, "Nova").click();
    const folder = await folderOf(page, "Nova");
    await writeFile(join(folder, "hello.md"), "# Hello\n");
    const review = page.getByRole("region", { name: "Tool approval" });

    gateway.script([{ calls: [{ name: "ls", arguments: { path: "." } }] }, { calls: [{ name: "read", arguments: { path: "hello.md" } }] }, { text: "Listed and read." }]);
    await send(page, "What is in your folder?");
    await expect(page.getByText("Listed and read.")).toBeVisible({ timeout: 30_000 });
    await expect(review).toHaveCount(0);
    const results = toolMessages(gateway);
    expect(results.some((text) => text.includes("hello.md") && !text.includes("not found"))).toBe(true);
    expect(results.some((text) => text.includes("# Hello"))).toBe(true);
    await idle(page);

    gateway.script([{ calls: [{ name: "read", arguments: { path: "/etc/hosts" } }] }, { text: "Read the hosts file." }]);
    await send(page, "Read the hosts file");
    await expect(review).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow once" }).click();
    await expect(page.getByText("Read the hosts file.")).toBeVisible({ timeout: 30_000 });
  });
});

test("writing onto a broken link refuses by name; with replace_link the file takes the link's place", async () => {
  await withCrew(async ({ page, gateway }) => {
    await row(page, "Nova").click();
    const folder = await folderOf(page, "Nova");
    await symlink(join(folder, "gone", "target.md"), join(folder, "notes.md"));
    const review = page.getByRole("region", { name: "Tool approval" });

    gateway.script([{ calls: [{ name: "write", arguments: { path: "notes.md", content: "First" } }] }, { text: "The link is broken." }]);
    await send(page, "Write the notes");
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("The link is broken.")).toBeVisible({ timeout: 30_000 });
    expect(toolMessages(gateway).some((text) => text.includes("notes.md is a link to") && text.includes("replace_link"))).toBe(true);
    expect(toolMessages(gateway).some((text) => text.includes("ENOENT"))).toBe(false);
    await idle(page);

    gateway.script([{ calls: [{ name: "write", arguments: { path: "notes.md", content: "Second", replace_link: true } }] }, { text: "Replaced it." }]);
    await send(page, "Replace the link with the notes");
    await expect(page.getByText("Replaced it.")).toBeVisible({ timeout: 30_000 });
    expect((await lstat(join(folder, "notes.md"))).isSymbolicLink()).toBe(false);
    expect(await readFile(join(folder, "notes.md"), "utf8")).toBe("Second");
  });
});
