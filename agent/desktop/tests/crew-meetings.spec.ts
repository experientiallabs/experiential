import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { openChannelSettings } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "whisper-1", "deepgram-nova-3"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));

async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  return { app, page };
}

test("Crew meeting notes: import audio, transcribe through the gateway, have a bot write the notes; a channel plan", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-meetings-"));
  const gateway = await startFakeGateway([], MODELS);
  gateway.onPost((request) => request.path === "/v1/audio/transcriptions"
    ? { status: 200, body: { utterances: [
      { start: 0, end: 4, speaker: 0, transcript: "We ship the beta on Friday." },
      { start: 5, end: 9, speaker: 1, transcript: "I will write the release notes." },
    ] } }
    : { status: 404, body: { error: { message: "not here" } } });
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await expect(sidebar.getByRole("button", { name: "Nova", exact: true })).toBeVisible();

    // The native open dialog answers a short audio file.
    const audio = join(root, "Beta planning.wav");
    await writeFile(audio, new Uint8Array(64));
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [path] })) as typeof dialog.showOpenDialog; }, audio);

    await openWorkspaceEntry(page, "Meeting notes");
    const notesPage = page.getByRole("region", { name: "Meeting notes" }).filter({ has: page.getByRole("heading", { name: "Meeting notes", level: 1 }) });
    await expect(notesPage.getByText("Record a meeting, import a recording, or drop an audio file here.")).toBeVisible();
    await notesPage.getByRole("button", { name: "Import audio" }).click();
    await expect(notesPage.getByRole("heading", { name: "Beta planning" })).toBeVisible({ timeout: 30_000 });
    await expect(notesPage.getByRole("region", { name: "Transcript" })).toContainText("We ship the beta on Friday.");
    await expect(notesPage.getByRole("region", { name: "Transcript" })).toContainText("Speaker 2");

    // The transcription went to the gateway with the Deepgram model from /v1/models.
    const posted = gateway.requests.filter((request) => request.path === "/v1/audio/transcriptions");
    expect(posted).toHaveLength(1);
    expect(String(posted[0]!.headers["content-type"])).toMatch(/^multipart\/form-data/);
    expect(String(posted[0]!.body)).toMatch(/name="model"\r\n\r\ndeepgram-nova-3\r\n/);
    expect(gateway.requests.some((request) => request.method === "GET" && request.path === "/v1/models")).toBe(true);

    const folder = join(root, "app", "crew", "files", "team", "meetings");
    const files = await readdir(folder);
    expect(files).toHaveLength(1);
    expect(files[0]).toMatch(/^\d{4}-\d{2}-\d{2}-beta-planning\.md$/);
    const text = await readFile(join(folder, files[0]!), "utf8");
    expect(text).toContain("# Beta planning");
    expect(text).toContain("[0:00] Speaker 1: We ship the beta on Friday.");
    expect(text).toContain("- Model: deepgram-nova-3");

    // Summarize with Nova: Nova reads the transcript and writes the notes into the note.
    const noteId = await page.evaluate(async () => (await window.desktop.crew.invoke("meetings", "snapshot") as { notes: { id: string }[] }).notes[0]!.id);
    gateway.script([
      { calls: [{ name: "meeting_notes_read", arguments: { note_id: noteId } }] },
      { calls: [{ name: "post_meeting_notes", arguments: { note_id: noteId, summary: "The beta ships Friday.", decisions: ["Ship the beta Friday"], action_items: [{ item: "Write the release notes", owner: "Speaker 2" }], attendees: ["Ana", "Ben"] } }] },
      { text: "The notes are in." },
    ]);
    await notesPage.getByRole("button", { name: "Summarize with..." }).click();
    await page.getByRole("menu", { name: "Summarize with" }).getByRole("menuitem", { name: "Nova" }).click();
    await expect(notesPage.getByRole("region", { name: "Notes" })).toContainText("The beta ships Friday.", { timeout: 30_000 });
    await expect(notesPage.getByRole("region", { name: "Notes" })).toContainText("Write the release notes");
    expect(await readFile(join(folder, files[0]!), "utf8")).toContain("### Summary\n\nThe beta ships Friday.");
    const prompt = JSON.stringify(gateway.completions()[0]!.messages);
    expect(prompt).toContain(`note id ${noteId}`);

    // Escape leaves to the chat: Nova's reply shows the Meeting notes card.
    await page.keyboard.press("Escape");
    await expect(notesPage).toHaveCount(0);
    await sidebar.getByRole("button", { name: /^Nova(, new reply)?$/ }).click();
    const card = page.getByRole("main").getByRole("region", { name: "Meeting notes" });
    await expect(card).toContainText("Ship the beta Friday");
    await expect(card).toContainText("Ana, Ben");
    await card.getByRole("button", { name: "Open note" }).click();
    await expect(notesPage.getByRole("heading", { name: "Beta planning" })).toBeVisible();
    await page.getByRole("button", { name: "Back to chat" }).click();

    // A channel's shared plan, edited by hand.
    await sidebar.getByRole("button", { name: "Launch team", exact: true }).click();
    await openChannelSettings(page, "Plan");
    await page.getByRole("button", { name: "Write one", exact: true }).click();
    await page.getByRole("textbox", { name: "Plan" }).fill("# Launch\n\n- Ship the beta");
    await page.getByRole("button", { name: "Save", exact: true }).click();
    await expect(page.getByText(/^v1 · /)).toBeVisible();
    await expect(page.getByLabel("Plan", { exact: true }).getByRole("listitem")).toHaveText("Ship the beta");
    expect(errors).toEqual([]);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
