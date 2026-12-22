import { expect, test, type Page } from "@playwright/test";
import { readdir, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { FakeGateway } from "../../src/testing/fake-gateway.js";
import { MODELS, openWorkspaceEntry } from "./crew-helpers.js";
import { row, send, toolMessages, withCrew } from "./crew-knowledge-helpers.js";

type Card = { id: string; title: string; status: string; result: string; versions: unknown[] };
const cards = (page: Page) => page.evaluate(() => window.desktop.crew.invoke("board", "list")) as Promise<Card[]>;
const lastUser = (gateway: FakeGateway) => JSON.stringify((gateway.completions().at(-1)!.messages as { role: string }[]).filter((message) => message.role === "user").at(-1));
const exists = (path: string) => stat(path).then(() => true, () => false);
async function teamFolder(root: string): Promise<string> {
  const walk = async (dir: string): Promise<string | null> => {
    for (const entry of await readdir(dir, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue;
      const path = join(dir, entry.name);
      if (entry.name === "team" && dir.endsWith("files")) return path;
      const found = await walk(path);
      if (found) return found;
    }
    return null;
  };
  return (await walk(join(root, "app")))!;
}

test("board card review: a bot's result, Request changes reruns with the comment, Approve moves it to Done, Delete card asks first", async () => {
  await withCrew(async ({ page, gateway }) => {
    await openWorkspaceEntry(page, "Board");
    const board = page.getByRole("region", { name: "Board", exact: true });
    await board.getByRole("button", { name: "New card", exact: true }).click();
    const create = page.getByRole("dialog", { name: "New card" });
    await create.getByLabel("Title").fill("Write the summary");
    await create.getByRole("button", { name: "Add card" }).click();
    await expect(board.getByRole("region", { name: "To do" }).getByRole("button", { name: "Write the summary", exact: true })).toBeVisible();
    const id = (await cards(page))[0]!.id;

    gateway.script([{ calls: [{ name: "board_update_card", arguments: { id: id.slice(0, 8), result: "Version one." } }] }, { text: "Done." }]);
    await board.getByRole("button", { name: "Write the summary", exact: true }).click();
    let dialog = page.getByRole("dialog", { name: "Write the summary" });
    await dialog.getByRole("button", { name: /^Owner:/ }).click();
    await page.getByRole("menu", { name: "Owner" }).getByRole("menuitemcheckbox", { name: "Orin" }).click();
    await dialog.getByRole("button", { name: "Save", exact: true }).click();
    await expect.poll(async () => (await cards(page))[0]!.status, { timeout: 45_000 }).toBe("review");
    expect(lastUser(gateway)).toContain("Write the summary");

    const openCard = async (column: string) => {
      if (!await page.getByRole("dialog", { name: "Write the summary" }).count()) await board.getByRole("region", { name: column }).getByRole("button", { name: "Write the summary", exact: true }).click();
      return page.getByRole("dialog", { name: "Write the summary" });
    };
    dialog = await openCard("Review");
    await expect(dialog.getByRole("region", { name: "Result" })).toContainText("Version one.");
    await dialog.getByRole("textbox", { name: "Comment" }).fill("Make it shorter");
    gateway.script([{ calls: [{ name: "board_update_card", arguments: { id: id.slice(0, 8), result: "Version two." } }] }, { text: "Shorter now." }]);
    await dialog.getByRole("button", { name: "Request changes" }).click();
    await expect.poll(async () => (await cards(page))[0]!.result, { timeout: 45_000 }).toBe("Version two.");
    await expect.poll(async () => (await cards(page))[0]!.status, { timeout: 45_000 }).toBe("review");
    expect(lastUser(gateway)).toContain("Make it shorter");

    dialog = await openCard("Review");
    await expect(dialog.getByText("Earlier versions (1)")).toBeVisible();
    await dialog.getByRole("button", { name: "Approve", exact: true }).click();
    await expect.poll(async () => (await cards(page))[0]!.status).toBe("done");

    if (await page.getByRole("dialog", { name: "Write the summary" }).count()) await page.keyboard.press("Escape");
    const done = board.getByRole("region", { name: "Done" });
    if (!await done.getByRole("button", { name: "Write the summary", exact: true }).count()) await board.getByRole("button", { name: /^Show Done/ }).click();
    await done.getByRole("button", { name: "Write the summary", exact: true }).click();
    dialog = page.getByRole("dialog", { name: "Write the summary" });
    await dialog.getByRole("button", { name: "Delete card" }).click();
    await expect(dialog.getByText("Delete this card?")).toBeVisible();
    await dialog.getByRole("button", { name: "Delete", exact: true }).click();
    await expect.poll(async () => (await cards(page)).length).toBe(0);
  });
});

test("team files: New folder (a bad name is refused), Rename from the row's menu, Delete after the confirm", async () => {
  await withCrew(async ({ app, page, root }) => {
    await writeFile(join(root, "dropped.txt"), "dropped bytes");
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [path] }); }, join(root, "dropped.txt"));
    await openWorkspaceEntry(page, "Files");
    const files = page.getByRole("region", { name: "Files page" });
    const fileRow = (name: string) => files.getByRole("button", { name: new RegExp(`^${name.replace(".", "\\.")} (?!actions)`) });
    await files.getByRole("button", { name: "Upload", exact: true }).click();
    await expect(fileRow("dropped.txt")).toBeVisible();
    const team = await teamFolder(root);

    await files.getByRole("button", { name: "New folder", exact: true }).click();
    const field = files.getByRole("textbox", { name: "New folder name" });
    await field.fill("Specs"); await field.press("Enter");
    await expect(files.locator(".files-row").filter({ hasText: "Specs" })).toContainText("Folder");
    expect((await stat(join(team, "Specs"))).isDirectory()).toBe(true);
    await files.getByRole("button", { name: "New folder", exact: true }).click();
    await files.getByRole("textbox", { name: "New folder name" }).fill("..");
    await files.getByRole("textbox", { name: "New folder name" }).press("Enter");
    await expect(files.getByRole("alert")).toBeVisible();
    await files.getByRole("textbox", { name: "New folder name" }).press("Escape");

    await files.getByRole("button", { name: "dropped.txt actions" }).click();
    await page.getByRole("menuitem", { name: "Rename" }).click();
    const rename = files.getByRole("textbox", { name: "New name" });
    await expect(rename).toHaveValue("dropped.txt");
    await rename.fill("renamed.txt"); await rename.press("Enter");
    await expect(fileRow("renamed.txt")).toBeVisible();
    expect(await exists(join(team, "renamed.txt"))).toBe(true);
    expect(await exists(join(team, "dropped.txt"))).toBe(false);

    await app.evaluate(({ dialog }) => {
      const boxes: { message?: string }[] = [];
      (globalThis as { boxes?: typeof boxes }).boxes = boxes;
      dialog.showMessageBox = (async (...args: unknown[]) => { boxes.push(args.at(-1) as { message?: string }); return { response: 1, checkboxChecked: false }; }) as never;
    });
    await files.getByRole("button", { name: "renamed.txt actions" }).click();
    await page.getByRole("menuitem", { name: "Delete" }).click();
    await expect(fileRow("renamed.txt")).toHaveCount(0);
    expect(await app.evaluate(() => (globalThis as { boxes?: { message?: string }[] }).boxes!.map((box) => box.message))).toEqual(["Delete renamed.txt?"]);
    expect(await exists(join(team, "renamed.txt"))).toBe(false);
  });
});

test("meeting Record: the header keeps the live timer, a bot lists and stops the recording, and it becomes a transcribed note", async () => {
  const models = [...MODELS, { id: "deepgram-nova-3", object: "model", created: 0, owned_by: "exp" }];
  await withCrew(async ({ page, gateway }) => {
    gateway.onPost((request) => request.path === "/v1/audio/transcriptions"
      ? { status: 200, body: { utterances: [{ start: 0, end: 3, speaker: 0, transcript: "We agreed on Friday." }] } }
      : { status: 404, body: { error: { message: "not here" } } });
    // The microphone, replaced by a tone (no device or OS permission).
    await page.evaluate(() => {
      navigator.mediaDevices.getUserMedia = async () => {
        const audio = new AudioContext();
        const tone = audio.createOscillator();
        const out = audio.createMediaStreamDestination();
        tone.connect(out); tone.start();
        return out.stream;
      };
    });
    await openWorkspaceEntry(page, "Meeting notes");
    await page.getByRole("button", { name: "Record", exact: true }).click();
    await expect(page.getByText("Recording this Mac's microphone. Let everyone in the meeting know.")).toBeVisible({ timeout: 15_000 });
    const header = page.getByRole("button", { name: /^Recording, \d+:\d{2}\. Open meeting notes$/ });
    await expect(header).toBeVisible();
    await page.keyboard.press("Escape");
    await row(page, "Nova").click();
    await expect(header).toBeVisible();

    gateway.script([{ calls: [{ name: "meeting_notes_list", arguments: {} }] }, { calls: [{ name: "meeting_recording_stop", arguments: {} }] }, { text: "Stopped the recording." }]);
    await send(page, "Stop the meeting recording");
    await expect(page.getByText("Stopped the recording.")).toBeVisible({ timeout: 30_000 });
    expect(toolMessages(gateway).some((text) => text.startsWith("Recording in progress ("))).toBe(true);
    await expect(header).toHaveCount(0, { timeout: 15_000 });
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.invoke("meetings", "snapshot")) as { notes: unknown[] }).notes.length, { timeout: 45_000 }).toBe(1);
    await openWorkspaceEntry(page, "Meeting notes");
    await expect(page.getByRole("region", { name: "Transcript" })).toContainText("We agreed on Friday.", { timeout: 30_000 });
  }, { models });
});
