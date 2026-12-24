/** A classic cloud session's chat: the turn view, a dropped stream, steering, stopping, waking up, and refusals. */
import { expect, test, type Page } from "@playwright/test";
import {
  agentNamed, callsMatching, chat, composerBox, createAgent, expectRichTurn, lastRunId, RICH_SCRIPT, sendCloud, stopButton, withCloud,
} from "./cloud-helpers.js";
import type { FakeCloudAgents } from "../../src/testing/fake-cloud-agents.js";

const NAME = "Digest";
/** Pre-creates "Digest" with the given state and opens it from the sidebar. */
async function openDigest(page: Page): Promise<void> {
  await page.getByTestId("cloud-sidebar").getByRole("button", { name: new RegExp(`^${NAME}, cloud session`) }).click();
  await expect(chat(page).getByTestId("cloud-empty")).toContainText("Runs in the cloud");
}
const digest = (state: Parameters<FakeCloudAgents["setAgentState"]>[1] = {}) => async (cloud: FakeCloudAgents) => {
  await createAgent(cloud, { name: NAME });
  if (Object.keys(state).length) cloud.setAgentState(agentNamed(cloud, NAME).agentId, state);
};
const id = (cloud: FakeCloudAgents) => agentNamed(cloud, NAME).agentId;

test("classic chat: a streamed turn shows reasoning collapsed, a tool step, the todo list and a quiet row for an unknown kind", async () => {
  await withCloud({ variant: "classic", before: digest() }, async ({ page, cloud }) => {
    await openDigest(page);
    cloud.scriptNextRun(id(cloud), RICH_SCRIPT);
    await sendCloud(page, "Write today's digest");
    await expect(composerBox(page)).toHaveValue("");
    await expect(chat(page).getByText("Write today's digest", { exact: true })).toBeVisible();
    await expectRichTurn(page);
    // The answer is drawn once, and the turn reads as finished.
    await expect(chat(page).getByTestId("turn")).toHaveCount(1);
    await expect(stopButton(page)).toHaveCount(0);
    expect(callsMatching(cloud, "POST", /\/runs$/).map((call) => call.body)).toEqual([{ prompt: "Write today's digest" }]);
    // Reopening the session reads the same turn from history, unknown kind included.
    await page.reload();
    await page.getByTestId("cloud-sidebar").getByRole("button", { name: new RegExp(`^${NAME}, cloud session`) }).click();
    await expectRichTurn(page);
  });
});

test("classic chat: a stream that closes mid-turn resumes and the answer shows exactly once, with no error", async () => {
  await withCloud({ variant: "classic", before: digest() }, async ({ page, cloud }) => {
    await openDigest(page);
    cloud.scriptNextRun(id(cloud), [
      { type: "text", delta: "Part one of the answer. " },
      { closeStream: true },
      { wait: 1500 },
      { type: "text", delta: "Part two of the answer." },
      { type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 0 },
    ]);
    await sendCloud(page, "Tell me in two parts");
    await expect(chat(page).getByText("Part one of the answer. Part two of the answer.")).toBeVisible({ timeout: 15_000 });
    await expect(stopButton(page)).toHaveCount(0);
    const text = await chat(page).locator(".cloud-scroll").innerText();
    expect(text.split("Part one of the answer.").length - 1).toBe(1);
    expect(text.split("Part two of the answer.").length - 1).toBe(1);
    await expect(chat(page).getByRole("alert")).toHaveCount(0);
    // The client resumed after the last event it had, on the same run.
    const streams = callsMatching(cloud, "GET", /\/events$/);
    expect(streams.length).toBeGreaterThanOrEqual(2);
    expect(Number(streams.at(-1)!.query.after)).toBeGreaterThan(0);
  });
});

test("classic chat: Enter during a turn steers it (Sent mid-turn) and Stop stops it", async () => {
  await withCloud({ variant: "classic", before: digest() }, async ({ page, cloud }) => {
    await openDigest(page);
    cloud.scriptNextRun(id(cloud), [
      { type: "text", delta: "Looking at the issues. " },
      { hold: true },
      { type: "text", delta: "Covered the risks too." },
      { type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 0 },
    ]);
    await sendCloud(page, "Summarize the issues");
    await expect(chat(page).getByText("Looking at the issues.")).toBeVisible({ timeout: 15_000 });
    await expect(composerBox(page)).toHaveAttribute("placeholder", `${NAME} is working. Enter sends into the turn`);
    await expect(stopButton(page)).toBeVisible();
    await sendCloud(page, "Also cover risks");
    await expect(composerBox(page)).toHaveValue("");
    const steered = chat(page).getByTestId("steered-message");
    await expect(steered).toContainText("Also cover risks");
    await expect(steered).toContainText("Sent mid-turn");
    const runId = lastRunId(cloud, id(cloud));
    expect(cloud.calls("POST", `/api/cloud-agents/${id(cloud)}/runs/${runId}/steer`).map((call) => call.body)).toEqual([{ text: "Also cover risks" }]);
    cloud.release(id(cloud));
    await expect(chat(page).getByText("Covered the risks too.")).toBeVisible({ timeout: 15_000 });
    await expect(stopButton(page)).toHaveCount(0);
    await expect(chat(page).getByTestId("turn")).toHaveCount(1);

    // A second turn, stopped.
    cloud.scriptNextRun(id(cloud), [{ type: "text", delta: "Starting a long job. " }, { hold: true }, { type: "text", delta: "Never shown." }]);
    await sendCloud(page, "Do the long job");
    await expect(chat(page).getByText("Starting a long job.")).toBeVisible({ timeout: 15_000 });
    await stopButton(page).click();
    const second = lastRunId(cloud, id(cloud));
    await expect.poll(() => cloud.calls("POST", `/api/cloud-agents/${id(cloud)}/runs/${second}/stop`).length).toBe(1);
    await expect(stopButton(page)).toHaveCount(0, { timeout: 15_000 });
    await expect(chat(page).getByText("You stopped this.")).toBeVisible();
    await expect(chat(page).getByText("Never shown.")).toHaveCount(0);
    expect(cloud.runs(id(cloud)).at(-1)!.run.state).toBe("aborted");
  });
});

test("classic chat: a sleeping machine shows Waking up with a progress bar until the answer arrives", async () => {
  await withCloud({ variant: "classic", cloud: { wakeMs: 3000 }, before: digest() }, async ({ page }) => {
    await openDigest(page);
    await sendCloud(page, "wake up");
    const waking = chat(page).getByTestId("cloud-waking");
    await expect(waking).toBeVisible();
    await expect(waking).toContainText("Waking up…");
    await expect(waking.getByRole("progressbar", { name: "Waking up…" })).toBeVisible();
    await expect(chat(page).getByText("Done: wake up")).toBeVisible({ timeout: 15_000 });
    await expect(waking).toHaveCount(0);
  });
});

test("classic chat: out of credits names the fix, Buy credits, and keeps the message", async () => {
  await withCloud({ variant: "classic", before: digest() }, async ({ page, cloud }) => {
    await openDigest(page);
    cloud.failNext("POST", "/api/cloud-agents/*/runs", 402, { error: "Not enough credits", code: "insufficient_credits" });
    await sendCloud(page, "Spend something");
    const line = chat(page).getByRole("alert");
    await expect(line).toContainText("Out of credits.");
    // Not clicked: it would open the browser.
    await expect(line.getByRole("button", { name: "Buy credits" })).toBeVisible();
    await expect(composerBox(page)).toHaveValue("Spend something");
    await line.getByRole("button", { name: "Dismiss" }).click();
    await expect(line).toHaveCount(0);
  });
});

test("classic chat: an unreachable server says so with Try again, and the next send works", async () => {
  await withCloud({ variant: "classic", before: digest() }, async ({ page, cloud }) => {
    await openDigest(page);
    cloud.failNext("POST", "/api/cloud-agents/*/runs", 0);
    await sendCloud(page, "Are you there");
    const line = chat(page).getByRole("alert");
    await expect(line).toContainText("Cannot reach Experiential. Check the connection.");
    await line.getByRole("button", { name: "Try again" }).click();
    await expect(line).toHaveCount(0);
    await expect(composerBox(page)).toHaveValue("Are you there");
    await composerBox(page).press("Enter");
    await expect(chat(page).getByText("Done: Are you there")).toBeVisible({ timeout: 15_000 });
  });
});

test("classic chat: a session stopped for credits shows the credits line without Dismiss", async () => {
  await withCloud({ variant: "classic", before: digest({ stoppedForCredits: true }) }, async ({ page }) => {
    await page.getByTestId("cloud-sidebar").getByRole("button", { name: `${NAME}, cloud session, Out of credits` }).click();
    const line = chat(page).getByRole("alert");
    await expect(line).toContainText("Out of credits.");
    await expect(line.getByRole("button", { name: "Buy credits" })).toBeVisible();
    await expect(line.getByRole("button", { name: "Dismiss" })).toHaveCount(0);
  });
});

test("classic: a key with no member shows the one-line problem and Create stays off", async () => {
  await withCloud({ variant: "classic", cloud: { createBlockedReason: "key_has_no_owner" } }, async ({ page, cloud }) => {
    await expect(page.getByTestId("cloud-sidebar")).toBeVisible({ timeout: 15_000 });
    await page.getByRole("button", { name: "New cloud session" }).click();
    const dialog = page.getByRole("dialog", { name: "New cloud session" });
    await expect(dialog.getByRole("alert")).toHaveText("This sign-in key belongs to no member. Sign in again to make your own.");
    await dialog.getByLabel("Name").fill("Blocked");
    await expect(dialog.getByRole("button", { name: "Create" })).toBeDisabled();
    expect(cloud.calls("POST", "/api/cloud-agents")).toEqual([]);
  });
});
