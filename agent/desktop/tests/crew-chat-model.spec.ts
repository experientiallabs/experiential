import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { box, composerAction, idle, launchCrew, say } from "./crew-chat-helpers.js";

/** experiential-large advertises three efforts (Persistent among them); experiential-small does not reason. */
const MODELS = [
  { id: "experiential-large", object: "model", created: 0, owned_by: "exp", supports_reasoning: true, supported_reasoning_efforts: ["low", "high", "persistent"] },
  { id: "experiential-small", object: "model", created: 0, owned_by: "exp", supports_reasoning: false },
];

async function withModels(run: (page: Page, gateway: FakeGateway, app: ElectronApplication) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-model-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const errors: string[] = []; launched.page.on("pageerror", (error) => errors.push(error.message));
    await run(launched.page, gateway, app);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
}

const settings = (page: Page) => page.getByLabel("Nova settings");
async function openModelSettings(page: Page) {
  await page.getByRole("button", { name: "Nova menu", exact: true }).click();
  await page.getByRole("menu", { name: "Nova menu" }).getByRole("menuitem", { name: /^Model: / }).click();
  await expect(settings(page).getByRole("radiogroup", { name: "Reasoning effort" })).toBeVisible();
}

test("Crew model and effort: the efforts a model offers, Persistent sent as is, a chat's own effort, and none for a model that does not reason", async () => {
  test.setTimeout(150_000);
  await withModels(async (page, gateway) => {
    // The header's Model item opens the bot's model settings: Auto plus the model's own efforts.
    await openModelSettings(page);
    const efforts = settings(page).getByRole("radiogroup", { name: "Reasoning effort" });
    await expect(efforts.getByRole("radio")).toHaveText(["Auto", "Low", "High", "Persistent"]);
    await efforts.getByRole("radio", { name: "Persistent" }).click();
    await expect(settings(page).getByText("Saved").first()).toBeVisible();
    gateway.script([{ text: "Thinking hard." }]);
    await say(page, "Go deep");
    await expect(page.getByText("Thinking hard.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(gateway.completions().at(-1)).toMatchObject({ model: "experiential-large", reasoning_effort: "persistent" });

    // The chat's own effort from "+": this message asks Low; the bot's setting stays Persistent.
    await composerAction(page, "Reasoning effort", /^Low/);
    await expect(page.getByText("Effort: Low")).toBeVisible();
    gateway.script([{ text: "Quick one." }]);
    await say(page, "Be quick");
    await expect(page.getByText("Quick one.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(gateway.completions().at(-1)).toMatchObject({ reasoning_effort: "low" });
    await expect(efforts.getByRole("radio", { name: "Persistent" })).toHaveAttribute("aria-checked", "true");
    await page.getByRole("button", { name: "Use the bot's effort" }).click();
    await expect(page.getByText("Effort: Low")).toHaveCount(0);

    // A model that does not reason: Auto only, and no effort in the request (the saved Persistent is not sent).
    await settings(page).getByRole("button", { name: /^Choose model/ }).first().click();
    await page.getByRole("dialog", { name: "Choose a model" }).getByRole("option", { name: /experiential-small/ }).click();
    await expect(efforts.getByRole("radio")).toHaveText(["Auto"]);
    gateway.script([{ text: "Plain answer." }]);
    await say(page, "Answer plainly");
    await expect(page.getByText("Plain answer.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(gateway.completions().at(-1)!.model).toBe("experiential-small");
    expect(gateway.completions().at(-1)!.reasoning_effort).toBeUndefined();
  });
});

test("Crew model in the chat: locked while a turn runs, named in the reply head when it is not the bot's, on the row's hover, and threads follow the bot again", async () => {
  test.setTimeout(150_000);
  await withModels(async (page, gateway) => {
    // The row's hover names the bot's model.
    await expect(page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true })).toHaveAttribute("title", /experiential-large/);

    // While the turn runs, the model chip is locked and says why.
    gateway.script([{ text: "Slow reply.", delayMs: 5000 }]);
    await say(page, "Take your time");
    const chip = page.locator(".crew-composer-row").getByRole("button", { name: /^Model, / });
    await expect(chip).toBeDisabled({ timeout: 15_000 });
    await expect(chip.locator("xpath=ancestor::span[@title][1]")).toHaveAttribute("title", "Stop this turn before changing its model");
    await expect(page.getByText("Slow reply.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(chip).toBeEnabled();

    // The chat's own model: the reply head names it.
    await chip.click();
    await page.getByRole("dialog", { name: "Choose a model" }).getByRole("option", { name: /experiential-small/ }).click();
    gateway.script([{ text: "From the small one." }]);
    await say(page, "Hi");
    await expect(page.getByText("From the small one.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const head = page.locator("[data-message$=':bot']").last().locator(".crew-msg-head");
    await expect(head).toContainText("experiential-small");
    await expect(page.locator("[data-message$=':bot']").first().locator(".crew-msg-head .crew-msg-model")).toHaveCount(0);

    // The bot's settings count the chats with a model of their own, and Switch them too makes them follow it.
    await openModelSettings(page);
    await expect(settings(page).getByText("Threads with a model of their own: 1.")).toBeVisible();
    await settings(page).getByRole("button", { name: "Switch them too" }).click();
    await expect(settings(page).getByText(/Threads with a model of their own/)).toHaveCount(0);
    await box(page).click();
    await expect(page.locator(".crew-composer-row").getByRole("button", { name: "Model, experiential-large" })).toBeVisible();
  });
});
