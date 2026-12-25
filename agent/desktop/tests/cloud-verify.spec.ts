/** Card verification before the first cloud agent: every create action leads to one verify step, which turns into the form once verified. */
import { expect, test, type Page } from "@playwright/test";
import { capabilitiesRead, chat, crewBotRow, localBot, openedUrls, recordOpened, sendCloud, withCloud } from "./cloud-helpers.js";
import { newFromMenu, runPaletteCommand, starterCrew } from "./crew-helpers.js";

const VERIFY = "Verify a card to create cloud agents.";
const verifyStep = (page: Page) => page.getByRole("dialog", { name: VERIFY });
/** The window comes back to the front (after the browser), which reads the capabilities again. */
const refocus = (page: Page) => page.evaluate(() => window.dispatchEvent(new Event("focus")));

test("classic: verification required keeps Make a cloud agent and New cloud session, both lead to Verify a card, then to the form", async () => {
  await withCloud({ variant: "classic", firstRun: true, before: async (cloud) => { cloud.setCapabilities({ verificationRequired: true }); } }, async ({ app, page, cloud }) => {
    await recordOpened(app);
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await start.getByRole("button", { name: /Make a cloud agent/ }).click();
    const step = verifyStep(page);
    await expect(step).toBeVisible();
    await step.getByTestId("cloud-verify").click();
    await expect.poll(() => openedUrls(app)).toEqual(["https://platform.experientiallabs.ai/credits?add-card=1"]);
    // Cancel, and the sidebar's New cloud session leads to the same step.
    await step.getByRole("button", { name: "Cancel" }).click();
    await expect(step).toHaveCount(0);
    await page.getByRole("button", { name: "New cloud session" }).click();
    await expect(verifyStep(page).getByTestId("cloud-verify")).toBeVisible();
    // A focus while still unverified keeps the step.
    await refocus(page);
    await page.waitForTimeout(500);
    await expect(verifyStep(page)).toBeVisible();
    // Verified in the browser: back in the window, the step is the form.
    cloud.setCapabilities({ verificationRequired: false });
    await refocus(page);
    const form = page.getByRole("dialog", { name: "New cloud session" });
    await expect(form).toBeVisible();
    await expect(verifyStep(page)).toHaveCount(0);
    await form.getByLabel("Name").fill("Verified");
    await form.getByRole("button", { name: "Create" }).click();
    await expect(chat(page).getByTestId("cloud-empty")).toHaveText("Verified");
    expect(cloud.agents().map((agent) => agent.name)).toEqual(["Verified"]);
  });
});

test("classic: a create the server refuses with verification_required lands on the verify step and makes nothing", async () => {
  await withCloud({ variant: "classic" }, async ({ page, cloud }) => {
    await expect(page.getByTestId("cloud-sidebar")).toBeVisible({ timeout: 15_000 });
    await page.getByRole("button", { name: "New cloud session" }).click();
    const form = page.getByRole("dialog", { name: "New cloud session" });
    await form.getByLabel("Name").fill("Too soon");
    // The account lost its verification after the window read it.
    cloud.setCapabilities({ verificationRequired: true });
    await form.getByRole("button", { name: "Create" }).click();
    await expect(verifyStep(page).getByTestId("cloud-verify")).toBeVisible();
    expect(cloud.calls("POST", "/api/cloud-agents").length).toBe(1);
    expect(cloud.agents()).toEqual([]);
  });
});

test("Crew: verification required keeps New cloud bot, ⌘K and Move to cloud, all on the verify step, then the Move form", async () => {
  await withCloud({ variant: "crew", before: async (cloud) => { cloud.setCapabilities({ verificationRequired: true }); } }, async ({ app, page, cloud }) => {
    await recordOpened(app);
    await starterCrew(page);
    await capabilitiesRead(cloud);
    await newFromMenu(page, "New cloud bot…");
    await expect(verifyStep(page).getByTestId("cloud-verify")).toBeVisible();
    await verifyStep(page).getByRole("button", { name: "Cancel" }).click();
    await runPaletteCommand(page, "New cloud bot");
    await expect(verifyStep(page).getByTestId("cloud-verify")).toBeVisible();
    await verifyStep(page).getByTestId("cloud-verify").click();
    await expect.poll(() => openedUrls(app)).toEqual(["https://platform.experientiallabs.ai/credits?add-card=1"]);
    await verifyStep(page).getByRole("button", { name: "Cancel" }).click();

    await localBot(page, "Juniper");
    await crewBotRow(page, "Juniper").click({ button: "right" });
    await page.getByRole("menuitem", { name: "More" }).click();
    await page.getByRole("menuitem", { name: "Move to cloud…" }).click();
    await expect(verifyStep(page).getByTestId("cloud-verify")).toBeVisible();
    cloud.setCapabilities({ verificationRequired: false });
    await refocus(page);
    const form = page.getByRole("dialog", { name: "Move Juniper to the cloud" });
    await expect(form.getByLabel("Name")).toHaveValue("Juniper");
    await form.getByRole("button", { name: "Move to cloud" }).click();
    await expect(chat(page)).toBeVisible();
    expect(cloud.agents().map((agent) => agent.name)).toEqual(["Juniper"]);
    await sendCloud(page, "hello");
    await expect(chat(page).getByText("Done: hello")).toBeVisible({ timeout: 15_000 });
  });
});
