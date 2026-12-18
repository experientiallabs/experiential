import { expect, test } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { box, idle, say, userTexts, withCrew } from "./crew-chat-helpers.js";

const workingFolder = (page: import("@playwright/test").Page) => page.evaluate(async () => {
  const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
  return (await window.desktop.state()).conversations.find((entry) => entry.id === nova.conversationId)!.workspace;
});

test("Crew chat: auto-accept edits writes without asking, and Put files back restores the file", async () => {
  await withCrew(async (page, gateway) => {
    await page.getByRole("button", { name: /^Before Nova acts/ }).click();
    await page.getByRole("radio", { name: /Auto-accept edits/ }).click();
    await page.keyboard.press("Escape");
    gateway.script([
      { calls: [{ name: "write", arguments: { path: "notes.md", content: "first\n" } }] },
      { text: "Wrote notes.md." },
    ]);
    await say(page, "Write the notes");
    await expect(page.getByText("Wrote notes.md.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(page.getByRole("region", { name: "Tool approval" })).toHaveCount(0);
    const folder = await workingFolder(page);
    expect(await readFile(`${folder}/notes.md`, "utf8")).toBe("first\n");

    gateway.script([
      { calls: [{ name: "write", arguments: { path: "notes.md", content: "second\n" } }] },
      { text: "Rewrote notes.md." },
    ]);
    await say(page, "Rewrite the notes");
    await expect(page.getByText("Rewrote notes.md.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(await readFile(`${folder}/notes.md`, "utf8")).toBe("second\n");
    const last = page.getByTestId("turn").last();
    await last.getByRole("button", { name: "Put files back" }).click();
    await last.getByRole("group", { name: "Put files back" }).getByRole("button", { name: "Put back" }).click();
    await expect(last.getByText("Files put back.")).toBeVisible({ timeout: 15_000 });
    expect(await readFile(`${folder}/notes.md`, "utf8")).toBe("first\n");
    await last.getByRole("button", { name: "Undo" }).click();
    await expect.poll(() => readFile(`${folder}/notes.md`, "utf8")).toBe("second\n");
  });
});

test("Crew chat: several questions at once show as tabs and send one composed answer", async () => {
  await withCrew(async (page, gateway) => {
    gateway.script([{ calls: [{ name: "ask_user", arguments: { question: "Which audience?", questions: [
      { question: "Which audience?", options: ["Developers", "Designers"] },
      { question: "Which channels?", options: ["Blog", "Email", "Social"], multiple: true },
    ] } }] }]);
    await say(page, "Plan the launch post");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    const card = page.getByRole("region", { name: "Questions" });
    await expect(card.getByRole("tab", { name: /Question 2/ })).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await card.getByText("Developers").click();
    await card.getByRole("tab", { name: /Question 2/ }).click();
    await card.getByText("Blog").click();
    await card.getByText("Email").click();
    gateway.script([{ text: "Got it." }]);
    await card.getByRole("button", { name: "Send answers" }).click();
    await expect(page.getByText("Got it.")).toBeVisible({ timeout: 30_000 });
    const sent = userTexts(gateway.completions().at(-1)!).join(" ");
    expect(sent).toContain("Developers");
    expect(sent).toContain("Blog");
    expect(sent).toContain("Email");
  });
});

test("Crew chat: a mermaid diagram renders as a picture, with its source a click away", async () => {
  await withCrew(async (page, gateway) => {
    gateway.script([{ text: "```mermaid\ngraph TD\n  Idea --> Build --> Ship\n```" }]);
    await say(page, "Draw the flow");
    const reply = page.locator("[data-message$=':bot']").last();
    await expect(reply.locator("img")).toHaveCount(1, { timeout: 30_000 });
    await reply.getByRole("button", { name: "Show source" }).click();
    await expect(reply.getByText("Idea --> Build --> Ship")).toBeVisible();
    await expect(box(page)).toBeEnabled();
  });
});
