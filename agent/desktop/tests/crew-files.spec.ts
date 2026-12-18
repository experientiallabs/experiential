import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { makePdf } from "../src/main/crew-features/files.fixture.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));

async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: [] } : { args: [resolve(".")] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  return { app, page };
}

/** Sends a message and approves the bot's first write in this chat. */
async function sendAndApprove(page: Page, text: string, reply: string) {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
  const review = page.getByRole("region", { name: "Tool approval" });
  await expect(review).toBeVisible({ timeout: 30_000 });
  await review.getByRole("button", { name: "Allow for this chat" }).click();
  await expect(page.getByText(reply, { exact: false })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
}

test("Crew files: a bot's files across conversations, previews, team uploads a bot reads, Show in folder and comments", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-files-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await expect(sidebar.getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
    const lead = await page.evaluate(async () => {
      const roster = await window.desktop.crew.roster();
      return roster.bots.find((bot) => bot.id === roster.channels[0]!.leadId)!.name;
    });

    // The lead writes a file in its own chat, then another while answering in the channel.
    await sidebar.getByRole("button", { name: lead, exact: true }).click();
    gateway.script([{ calls: [{ name: "write", arguments: { path: "hello.md", content: "# Hello\n\nFirst draft.\n" } }] }, { text: "I wrote hello.md." }]);
    await sendAndApprove(page, "Write a hello file", "I wrote hello.md.");
    await sidebar.getByRole("button", { name: "Launch team", exact: true }).click();
    gateway.script([{ calls: [{ name: "write", arguments: { path: "plan.md", content: "Launch plan\n" } }] }, { text: "The plan is in plan.md." }]);
    await sendAndApprove(page, "Draft the launch plan", "The plan is in plan.md.");

    // Files lists both under the bot that wrote them, with who changed them.
    await sidebar.getByRole("button", { name: "Team files" }).click();
    const files = page.getByRole("region", { name: "Files page" });
    await expect(files.getByRole("button", { name: "Back to chat" })).toBeFocused();
    await files.getByRole("navigation", { name: "Folders" }).getByRole("button", { name: lead, exact: true }).click();
    await expect(files.getByRole("region", { name: "Its folder" }).getByRole("button", { name: /^hello\.md / })).toContainText(`Made by ${lead}`);
    await expect(files.getByRole("region", { name: "In Launch team" }).getByRole("button", { name: /^plan\.md / })).toContainText(`Made by ${lead}`);

    // A comment goes to the bot's message box.
    await files.getByRole("button", { name: /^hello\.md / }).click();
    const preview = files.getByRole("region", { name: "Preview of hello.md" });
    await expect(preview.getByRole("heading", { name: "Hello", exact: true })).toBeVisible();
    await preview.getByRole("button", { name: "View source" }).click();
    await preview.getByRole("button", { name: "Comment on line 3" }).click();
    await preview.getByRole("textbox", { name: "Comment" }).fill("Make this friendlier");
    await preview.getByRole("button", { name: "Add comment" }).click();
    await expect(preview.getByRole("region", { name: "Comments" })).toContainText("Line 3");
    await preview.getByRole("button", { name: `Send to ${lead}` }).click();
    await expect(files).toHaveCount(0);
    await expect(page.getByRole("textbox", { name: "Message" })).toHaveValue("About hello.md, line 3: Make this friendlier");
    await page.getByRole("textbox", { name: "Message" }).fill("");

    // Team files: upload a PDF and a CSV through the picker, and a note as dropped bytes.
    await writeFile(join(root, "report.pdf"), makePdf([["Quarterly report", "Revenue grew"], ["Second page"]]));
    await writeFile(join(root, "budget.csv"), "Item,Cost\nLaptop,1200\nDesk,300\n");
    await app.evaluate(({ dialog }, paths) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: paths }); }, [join(root, "report.pdf"), join(root, "budget.csv")]);
    await sidebar.getByRole("button", { name: "Team files" }).click();
    await files.getByRole("button", { name: "Upload" }).click();
    await expect(files.getByRole("button", { name: /^report\.pdf (?!actions)/ })).toContainText("Uploaded by You");
    await page.evaluate(() => window.desktop.crew.invoke("files", "uploadBytes", "", "notes.txt", new TextEncoder().encode("dropped")));
    await expect(files.getByRole("button", { name: /^notes\.txt (?!actions)/ })).toBeVisible();

    await files.getByRole("button", { name: /^report\.pdf (?!actions)/ }).click();
    const pdf = files.getByRole("region", { name: "Preview of report.pdf" });
    await expect(pdf).toContainText("PDF · 2 pages");
    await expect(pdf).toContainText("Quarterly report");
    await expect(pdf).toContainText("Second page");
    await app.evaluate(({ shell }) => {
      (globalThis as { revealed?: string[] }).revealed = [];
      shell.showItemInFolder = (path: string) => { (globalThis as { revealed?: string[] }).revealed!.push(path); };
    });
    await pdf.getByRole("button", { name: "Show in folder" }).click();
    await expect.poll(() => app!.evaluate(() => (globalThis as { revealed?: string[] }).revealed)).toEqual([expect.stringMatching(/files[\\/]team[\\/]report\.pdf$/)]);

    await files.getByRole("button", { name: /^budget\.csv (?!actions)/ }).click();
    const table = files.getByRole("region", { name: "Preview of budget.csv" }).getByRole("table");
    await expect(table.getByRole("columnheader", { name: "Cost" })).toBeVisible();
    await expect(table.getByRole("cell", { name: "Laptop" })).toBeVisible();
    await table.getByRole("button", { name: "Cost" }).click();
    await expect(table.getByRole("row").nth(1)).toContainText("Desk");
    await page.keyboard.press("Escape");
    await expect(files).toHaveCount(0);

    // A bot reads the team file with its read-only tool, without an approval.
    const before = gateway.completions().length;
    gateway.script([{ calls: [{ name: "team_files_read", arguments: { path: "budget.csv" } }] }, { text: "The laptop costs 1200." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("What does the laptop cost?");
    await input.press("Enter");
    await expect(page.getByText("The laptop costs 1200.")).toBeVisible({ timeout: 30_000 });
    const [first, second] = gateway.completions().slice(before);
    expect(JSON.stringify(first!.tools)).toContain("team_files_read");
    expect(JSON.stringify(first!.tools)).not.toContain("team_files_write");
    expect(JSON.stringify(first!.messages)).toContain("one folder shared by everyone on the team");
    expect(JSON.stringify(second!.messages)).toContain("Laptop,1200");

    // The profile's Library tab lists the bot's files and turns on team edits.
    await page.getByRole("tab", { name: "Library" }).click();
    await expect(page.getByRole("region", { name: "In Launch team" })).toContainText("plan.md");
    await page.getByRole("switch", { name: /Can edit team files/ }).click();
    await expect(page.getByRole("switch", { name: /Can edit team files/ })).toBeChecked();
    expect(errors).toEqual([]);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
