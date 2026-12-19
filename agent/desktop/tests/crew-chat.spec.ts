import { expect, test } from "@playwright/test";
import { box, idle, say, userTexts, withCrew } from "./crew-chat-helpers.js";

test("Crew chat: Enter steers a working bot, ⌘Enter and Tab queue, and Stop keeps the queue", async () => {
  await withCrew(async (page, gateway) => {
    gateway.script([{ text: "Working on the outline.", delayMs: 3000 }, { text: "Added the risks section too." }]);
    await say(page, "Draft the launch outline");
    await expect(page.getByRole("button", { name: "Stop", exact: true }).first()).toBeVisible({ timeout: 15_000 });
    await say(page, "Also cover risks");
    await expect(page.getByText("Sent mid-turn")).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText("Added the risks section too.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    // The steer reached the model inside the same run: one run, and the follow-up request carries it.
    expect(await page.getByTestId("turn").count()).toBe(1);
    expect(userTexts(gateway.completions().at(-1)!).join(" ")).toContain("Also cover risks");

    gateway.script([{ text: "First pass done.", delayMs: 3000 }, { text: "Queued answer." }]);
    await say(page, "Write a summary");
    await expect(page.getByRole("button", { name: "Stop", exact: true }).first()).toBeVisible({ timeout: 15_000 });
    await box(page).fill("Then a tweet");
    await box(page).press(process.platform === "darwin" ? "Meta+Enter" : "Control+Enter");
    // The queue shows once, in the message box; the transcript does not repeat it.
    await expect(page.getByText(/^Next: your request/)).toHaveCount(0);
    await expect(page.getByRole("region", { name: "Queued messages" })).toContainText("Then a tweet");
    await box(page).fill("And a thread");
    await box(page).press(process.platform === "darwin" ? "Meta+Enter" : "Control+Enter");
    await expect(page.getByRole("region", { name: "Queued messages" })).toContainText("And a thread");
    await expect(page.getByText("Queued answer.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    // The two queued messages start as one turn, but each stays its own message (never one merged bubble).
    expect(await page.getByTestId("turn").count()).toBe(3);
    await expect(page.getByTestId("turn").last().locator(".crew-msg-user .crew-bubble")).toHaveText(["Then a tweet", "And a thread"]);

    gateway.script([{ text: "Slow work.", delayMs: 8000 }]);
    await say(page, "Do something slow");
    await expect(page.getByRole("button", { name: "Stop", exact: true }).first()).toBeVisible({ timeout: 15_000 });
    await box(page).fill("After the slow one");
    // Tab queues too (the shared steering keys, as in the classic app).
    await box(page).press("Tab");
    await expect(page.getByRole("region", { name: "Queued messages" })).toContainText("After the slow one");
    await page.getByRole("button", { name: "Stop", exact: true }).first().click();
    await idle(page);
    await expect(page.getByRole("region", { name: "Queued messages" })).toContainText("waiting for you");
    await expect(page.getByRole("region", { name: "Queued messages" })).toContainText("After the slow one");
  });
});

test("Crew chat: edit makes a second version with 1/2 arrows, and Regenerate makes a new reply version", async () => {
  await withCrew(async (page, gateway) => {
    gateway.script([{ text: "Paris is the capital." }]);
    await say(page, "What is the capital of France?");
    await expect(page.getByText("Paris is the capital.")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    gateway.script([{ text: "Rome is the capital." }]);
    const mine = page.getByLabel("Your message").first();
    await mine.hover();
    // Your own message's bar is Copy and Edit; the full menu is on right click.
    await mine.getByRole("button", { name: "Edit message" }).click();
    const editor = page.getByRole("textbox", { name: "Edit message" });
    await editor.fill("What is the capital of Italy?");
    await editor.press("Enter");
    await expect(page.getByText("Rome is the capital.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(page.getByText("2/2")).toBeVisible();
    // The edit replaced the earlier message in the model's context.
    expect(userTexts(gateway.completions().at(-1)!).join(" ")).not.toContain("France");
    await page.getByRole("button", { name: "Previous version" }).click();
    await expect(page.getByText("Paris is the capital.")).toBeVisible();
    await expect(page.getByText("1/2")).toBeVisible();

    gateway.script([{ text: "The capital is Paris, on the Seine." }]);
    const reply = page.locator("[data-message$=':bot']").last();
    await reply.hover();
    await reply.getByRole("button", { name: "More actions" }).click();
    await page.getByRole("menuitem", { name: "Regenerate response" }).click();
    await expect(page.getByText("The capital is Paris, on the Seine.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(page.locator("[data-message$=':bot']").last().getByText("2/2")).toBeVisible();
  });
});

test("Crew chat: find highlights hits across turns, export copies Markdown, Copy copies a reply", async () => {
  await withCrew(async (page, gateway, app) => {
    gateway.script([{ text: "The orbit of Mars is wide." }, { text: "Mars has two moons." }]);
    await say(page, "Tell me about the orbit");
    await expect(page.getByText("The orbit of Mars is wide.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await say(page, "And its moons?");
    await expect(page.getByText("Mars has two moons.")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    await page.keyboard.press(process.platform === "darwin" ? "Meta+f" : "Control+f");
    const find = page.getByRole("search", { name: "Find in this conversation" });
    await find.getByRole("textbox").fill("mars");
    await expect(find.getByRole("status")).toHaveText("2 of 2");
    await find.getByRole("textbox").press("Enter");
    await expect(find.getByRole("status")).toHaveText("1 of 2");
    await find.getByRole("textbox").press("Escape");
    await expect(find).toHaveCount(0);

    await page.getByRole("button", { name: "Nova menu" }).click();
    await page.getByRole("menuitem", { name: "Copy as Markdown" }).click();
    await expect.poll(() => app.evaluate(({ clipboard }) => clipboard.readText())).toContain("## Nova");
    const markdown = await app.evaluate(({ clipboard }) => clipboard.readText());
    expect(markdown).toContain("Tell me about the orbit");
    expect(markdown).toContain("Mars has two moons.");

    const reply = page.locator("[data-message$=':bot']").last();
    await reply.hover();
    await reply.getByRole("button", { name: "Copy message" }).click();
    await expect.poll(() => app.evaluate(({ clipboard }) => clipboard.readText())).toBe("Mars has two moons.");
  });
});

test("Crew chat: a long paste becomes an attached file the request carries by path", async () => {
  await withCrew(async (page, gateway) => {
    // About 950 characters on 10 lines: long by length, not by line count.
    const long = Array.from({ length: 10 }, (_, index) => `Line ${index + 1} of the pasted log `.padEnd(94, "x")).join("\n");
    expect(long.length).toBeGreaterThanOrEqual(900);
    await box(page).focus();
    await page.evaluate((text) => {
      const data = new DataTransfer();
      data.setData("text/plain", text);
      document.activeElement!.dispatchEvent(new ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true }));
    }, long);
    await expect(page.getByText("Pasted text")).toBeVisible();
    await expect(box(page)).toHaveValue("");
    gateway.script([{ text: "I read the log." }]);
    await say(page, "Summarize this");
    await expect(page.getByText("I read the log.")).toBeVisible({ timeout: 30_000 });
    const sent = userTexts(gateway.completions().at(-1)!).join(" ");
    expect(sent).toContain("attachments/pasted-");
    expect(sent).not.toContain("Line 7 of the pasted log");
  });
});

test("Crew chat: slash menu at the start only, and /new starts a fresh session", async () => {
  await withCrew(async (page, gateway) => {
    gateway.script([{ text: "Noted the color blue." }]);
    await say(page, "Remember the color blue");
    await expect(page.getByText("Noted the color blue.")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    await box(page).fill("/");
    const commands = page.getByRole("listbox", { name: "Commands" });
    await expect(commands.getByRole("option", { name: /\/goal/ })).toBeVisible();
    await expect(commands.getByRole("option", { name: /\/new/ })).toBeVisible();
    await box(page).fill("hello /");
    await expect(page.getByRole("option", { name: /\/goal/ })).toHaveCount(0);
    await box(page).fill("");

    gateway.script([{ text: "Hi, nice to meet you." }]);
    await say(page, "/new What did I tell you?");
    await expect(page.getByText("Hi, nice to meet you.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("separator").filter({ hasText: "Fresh start" })).toBeVisible();
    const fresh = userTexts(gateway.completions().at(-1)!).join(" ");
    expect(fresh).toContain("What did I tell you?");
    expect(fresh).not.toContain("color blue");
  });
});

test("Crew chat: a failed turn offers one Retry on the latest failure, and a stop is not an error", async () => {
  await withCrew(async (page, gateway) => {
    gateway.script(Array.from({ length: 8 }, () => ({ status: 500, error: "upstream exploded" })));
    await say(page, "First try");
    await expect(page.getByRole("button", { name: "Retry" })).toHaveCount(1, { timeout: 60_000 });
    await idle(page);
    gateway.script(Array.from({ length: 8 }, () => ({ status: 500, error: "upstream exploded" })));
    await say(page, "Second try");
    await expect(page.getByTestId("turn")).toHaveCount(2, { timeout: 30_000 });
    await idle(page);
    await expect(page.getByRole("button", { name: "Retry" })).toHaveCount(1);
    await expect(page.getByTestId("turn").last().getByRole("button", { name: "Retry" })).toHaveCount(1);

    gateway.script([{ text: "Slow.", delayMs: 8000 }]);
    await say(page, "Take your time");
    await expect(page.getByRole("button", { name: "Stop", exact: true }).first()).toBeVisible({ timeout: 15_000 });
    await page.getByRole("button", { name: "Stop", exact: true }).first().click();
    await idle(page);
    const stopped = page.getByTestId("turn").last();
    await expect(stopped).toContainText("You stopped this.");
    await expect(stopped.getByRole("alert")).toHaveCount(0);
  });
});

test("Crew chat: a reply's table renders, a remote image waits behind Load image, and a link shows its card on hover", async () => {
  await withCrew(async (page, gateway) => {
    gateway.script([{ text: "| Plan | Price |\n| --- | --- |\n| Free | 0 |\n| Pro | 20 |\n\n![chart](https://example.com/chart.png)\n\nSee [the PR](https://github.com/acme/rocket/pull/42)." }]);
    await say(page, "Show me the plans");
    const reply = page.locator("[data-message$=':bot']").last();
    await expect(reply.getByRole("table")).toBeVisible({ timeout: 30_000 });
    await expect(reply.getByRole("cell", { name: "Pro" })).toBeVisible();
    await expect(reply.getByRole("button", { name: "Load image from example.com" })).toBeVisible();
    await expect(reply.locator("img")).toHaveCount(0);
    await reply.getByRole("link", { name: "the PR" }).or(reply.getByRole("button", { name: "the PR" })).hover();
    await expect(page.getByRole("tooltip")).toContainText("Pull request", { timeout: 2000 });
    await expect(page.getByRole("tooltip")).toContainText("acme/rocket");
  });
});
