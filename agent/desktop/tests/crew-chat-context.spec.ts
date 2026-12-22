import { expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { box, idle, launchCrew, say } from "./crew-chat-helpers.js";

/** Models with a known context window, so the ring can say how full the chat is. */
const WINDOWED = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp", context_window_tokens: 200_000 }));

test("Crew chat context: the ring warns near the window, and /compact carries a summary instead of the old transcript", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-context-"));
  const gateway = await startFakeGateway([], WINDOWED);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));

    // 170k of a 200k window: the ring reads 85% in its warning tone.
    gateway.script([{ text: "Read the whole thing.", promptTokens: 170_000 }]);
    await say(page, "Check the long file");
    await expect(page.getByText("Read the whole thing.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const ring = page.getByRole("button", { name: /^Context \d+%$/ });
    await expect(ring).toHaveAccessibleName("Context 85%");
    await expect(ring).toHaveAttribute("data-tone", "warn");

    // /compact from the slash menu: the model writes a summary, and the next turn carries it, not the old messages.
    gateway.script([{ text: "SUMMARY-OF-EARLIER-WORK" }, { text: "Continuing." }]);
    await box(page).focus();
    await box(page).pressSequentially("/comp", { delay: 30 });
    await page.getByRole("listbox", { name: "Commands" }).getByRole("option", { name: /\/compact/ }).click();
    await expect.poll(() => gateway.completions().length, { timeout: 20_000 }).toBe(2);
    await say(page, "Go on");
    await expect(page.getByText("Continuing.")).toBeVisible({ timeout: 30_000 });
    const sent = JSON.stringify(gateway.completions().at(-1)!.messages);
    expect(sent).toContain("SUMMARY-OF-EARLIER-WORK");
    expect(sent).not.toContain("Check the long file");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
