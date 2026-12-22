import { expect, test, type Page } from "@playwright/test";
import { box, idle, say, userTexts, withCrew } from "./crew-chat-helpers.js";

const reply = (page: Page) => page.locator("[data-message$=':bot']").last();
/** Selects a reply paragraph the way a person does (dragging across it), which offers Quote and Cite. */
async function select(page: Page, text: string) {
  const box = (await reply(page).getByText(text).boundingBox())!;
  await page.mouse.move(box.x + 1, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width - 1, box.y + box.height / 2, { steps: 5 });
  await page.mouse.up();
}

test("Crew citations: cite passages with comments as chips, send them, go to their source, and jump from a reply strip", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway) => {
    gateway.script([{ text: "The launch is on Friday.\n\nWe need three sources first." }]);
    await say(page, "Plan the launch");
    await expect(reply(page)).toContainText("three sources", { timeout: 30_000 });
    await idle(page);

    // Two citations, the first with a comment; the composer stacks them as chips.
    await select(page, "The launch is on Friday.");
    await page.getByRole("button", { name: "Cite" }).click();
    const form = page.getByRole("form", { name: "Cite this passage" });
    await form.getByRole("textbox", { name: "Comment (optional)" }).fill("why?");
    await form.getByRole("button", { name: "Add citation" }).click();
    await select(page, "We need three sources first.");
    await page.getByRole("button", { name: "Cite" }).click();
    await form.getByRole("button", { name: "Add citation" }).click();
    const chips = page.locator(".crew-composer").getByRole("list", { name: "Citations" });
    await expect(chips.getByRole("listitem")).toHaveCount(2);

    // Edit a comment in its details, then send: the message carries both passages and the comment.
    await chips.getByRole("button", { name: /^Citation: We need three sources/ }).click();
    const details = page.getByRole("dialog", { name: "Citation details" });
    await details.getByRole("textbox", { name: "Comment" }).fill("which ones?");
    await details.getByRole("button", { name: "Save comment" }).click();
    gateway.script([{ text: "Here is why." }]);
    await say(page, "Can we move it?");
    await expect(page.getByText("Here is why.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const sent = userTexts(gateway.completions().at(-1)!).join(" ");
    expect(sent).toContain("The launch is on Friday.");
    expect(sent).toContain("(comment: why?)");
    expect(sent).toContain("(comment: which ones?)");
    expect(sent).toContain("Can we move it?");
    await expect(chips).toHaveCount(0);

    // The sent bubble shows two citation chips; one goes to its source and flashes it.
    const bubble = page.locator("[data-message$=':user']").last();
    const sentChips = bubble.getByRole("list", { name: "Citations" }).getByRole("listitem");
    await expect(sentChips).toHaveCount(2);
    await expect(bubble).not.toContainText("Cited:");
    await sentChips.first().click();
    await expect(page.locator("[data-message$=':bot']").first()).toHaveAttribute("data-flash", "");

    // Cmd/Ctrl+Enter in the cite form adds the citation and sends.
    gateway.script([{ text: "Sent with one citation." }]);
    await select(page, "Here is why.");
    await page.getByRole("button", { name: "Cite" }).click();
    await form.getByRole("textbox", { name: "Comment (optional)" }).fill("more please");
    await form.getByRole("textbox", { name: "Comment (optional)" }).press("ControlOrMeta+Enter");
    await expect(page.getByText("Sent with one citation.")).toBeVisible({ timeout: 30_000 });
    expect(userTexts(gateway.completions().at(-1)!).join(" ")).toContain("(comment: more please)");
    await idle(page);

    // A quoted reply's strip jumps to the original message.
    await select(page, "Sent with one citation.");
    await page.getByRole("button", { name: "Quote" }).click();
    await page.getByRole("button", { name: "Jump to original message" }).click();
    await expect(reply(page)).toHaveAttribute("data-flash", "");
    await expect(box(page)).toBeVisible();
  });
});
