import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, installTestEncryption } from "./credentials.js";

const userTexts = (body: Record<string, unknown>) => (body.messages as { role: string; content: unknown }[])
  .filter((message) => message.role === "user").map((message) => JSON.stringify(message.content));

async function withClassic(run: (page: Page, gateway: FakeGateway) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-steering-"));
  const gateway = await startFakeGateway();
  let app: ElectronApplication | undefined;
  try {
    app = await electron.launch({ chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off", HOME: root, TMPDIR: tmpdir(),
        ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl },
    });
    await installTestEncryption(app, root, encryptTestCredentials({ hostedKey: "xpl_test_steering", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const project = join(root, "acme-api");
    await mkdir(project);
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [path] }); }, project);
    const page = await app.firstWindow();
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect(page.getByTitle("Remote gateway connected", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Add project", exact: true }).click();
    await run(page, gateway);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
}

const box = (page: Page) => page.getByRole("textbox", { name: "Message" });
const stop = (page: Page) => page.getByRole("button", { name: "Stop", exact: true });
const idle = (page: Page) => expect(stop(page)).toHaveCount(0, { timeout: 30_000 });

test("classic: Enter steers the running turn into its next model request, Tab queues a follow-up for after it", async () => {
  await withClassic(async (page, gateway) => {
    gateway.script([{ text: "Working on the outline.", delayMs: 3000 }, { text: "Added the risks section too." }]);
    await box(page).fill("Draft the launch outline");
    await box(page).press("Enter");
    await expect(stop(page)).toBeVisible({ timeout: 15_000 });
    // The box stays open while the turn runs.
    await expect(box(page)).toBeEditable();
    await expect(box(page)).toHaveAttribute("placeholder", /Enter steers, Tab queues/);
    await box(page).fill("Also cover risks");
    // One button in the send slot, as in Crew: with text in the box it sends into the turn, Stop waits for an empty box.
    await expect(stop(page)).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Send into the running turn" })).toBeVisible();
    await box(page).press("Enter");
    await expect(box(page)).toHaveValue("");
    await expect(page.getByTestId("steered-message")).toContainText("Also cover risks", { timeout: 15_000 });
    await expect(page.getByTestId("steered-message")).toContainText("Sent mid-turn");
    await expect(page.getByText("Added the risks section too.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    // One turn, and the model's next request inside it carried the steer.
    await expect(page.getByTestId("turn")).toHaveCount(1);
    expect(userTexts(gateway.completions().at(-1)!).join(" ")).toContain("Also cover risks");

    gateway.script([{ text: "First pass done.", delayMs: 3000 }, { text: "Queued answer." }]);
    await box(page).fill("Write a summary");
    await box(page).press("Enter");
    await expect(stop(page)).toBeVisible({ timeout: 15_000 });
    await box(page).fill("Then a tweet");
    await box(page).press("Tab");
    // The queue is the message box's own top strip, never a tray above it.
    const queue = page.getByTestId("conversation-composer").getByRole("region", { name: "Queued messages" });
    await expect(queue).toContainText("Then a tweet");
    await expect(queue).toContainText("1 queued message");
    await expect(box(page)).toHaveValue("");
    // Edit puts a queued message back in the box; queueing it again with ⌘Enter keeps it waiting.
    await queue.getByRole("button", { name: "Edit queued message" }).click();
    await expect(box(page)).toHaveValue("Then a tweet");
    await expect(queue).toHaveCount(0);
    await box(page).press(process.platform === "darwin" ? "Meta+Enter" : "Control+Enter");
    await expect(queue).toContainText("Then a tweet");
    await expect(page.getByText("Queued answer.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(queue).toHaveCount(0);
    await expect(page.getByTestId("turn")).toHaveCount(3);
    expect(userTexts(gateway.completions().at(-1)!).join(" ")).toContain("Then a tweet");

    // Esc with an empty box stops the turn; the queue then waits for the person.
    gateway.script([{ text: "Slow work.", delayMs: 8000 }]);
    await box(page).fill("Do something slow");
    await box(page).press("Enter");
    await expect(stop(page)).toBeVisible({ timeout: 15_000 });
    await box(page).fill("After the slow one");
    await box(page).press("Alt+Enter");
    await expect(queue).toContainText("After the slow one");
    await box(page).press("Escape");
    await idle(page);
    await expect(queue).toContainText("waiting for you");
    await queue.getByRole("button", { name: "Delete queued message" }).click();
    await expect(queue).toHaveCount(0);
  });
});
