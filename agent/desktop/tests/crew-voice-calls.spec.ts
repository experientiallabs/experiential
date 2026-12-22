import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { composerAction } from "./crew-chat-helpers.js";
import { allowIfAsked, bodies, feedMicrophone, launchCrew, MODELS, openAppSettings, serveMedia, wav } from "./crew-voice-helpers.js";

/** Runs a test with Crew open on Nova, a gateway that speaks and hears `heard` in turn, and the microphone fed `clip`. */
async function withCall(clip: Buffer, heard: string[], body: (page: Page, gateway: FakeGateway, app: ElectronApplication) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-calls-"));
  const audio = join(root, "speech.wav");
  await writeFile(audio, clip);
  const gateway = await startFakeGateway([], MODELS);
  serveMedia(gateway, () => heard.shift() ?? "");
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, audio);
    app = launched.app;
    const errors: string[] = []; launched.page.on("pageerror", (error) => errors.push(error.message));
    await feedMicrophone(launched.page, clip);
    await body(launched.page, gateway, app);
    expect(errors).toEqual([]);
  } finally { await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); }
}
const spoken = (gateway: FakeGateway) => bodies(gateway, "/v1/audio/speech").map((body) => String(body.input));
/** About a second of "speech", then a pause longer than the call's turn pause (the clip loops). */
const SPEECH_CLIP = wav(1, 3);
const SILENCE = wav(0, 2);

/** Records every phase text the call strip shows from now on. */
async function recordPhases(page: Page): Promise<() => Promise<string[]>> {
  await page.evaluate(() => {
    const seen: string[] = [];
    (window as unknown as { __phases: string[] }).__phases = seen;
    const check = () => { for (const node of document.querySelectorAll(".crew-call-phase [aria-live], .crew-call-words")) { const text = node.textContent ?? ""; if (text && !seen.includes(text)) seen.push(text); } };
    new MutationObserver(check).observe(document.body, { subtree: true, childList: true, characterData: true });
  });
  return () => page.evaluate(() => (window as unknown as { __phases: string[] }).__phases);
}

test("Crew call: it checks availability, says where your voice goes, and hangs up by itself after the minutes of silence set in Settings", async () => {
  test.setTimeout(120_000);
  await withCall(SILENCE, [], async (page, _gateway, app) => {
    // Settings > Voice and media: hang up after 1 minute of silence.
    const dialog = await openAppSettings(app, page, "Voice and media");
    await dialog.getByRole("button", { name: /^Hang up after this much silence:/ }).click();
    await page.getByRole("menu", { name: "Hang up after this much silence" }).getByRole("menuitemcheckbox", { name: "1 min", exact: true }).click();
    await expect(dialog.getByRole("button", { name: "Hang up after this much silence: 1 min" })).toBeVisible();
    await page.keyboard.press("Escape");

    const phases = await recordPhases(page);
    await page.clock.install();
    await page.getByRole("button", { name: "Call Nova" }).click();
    const bar = page.getByRole("region", { name: "Call with Nova" });
    await expect(bar).toContainText("Listening");
    await expect(bar).toContainText("Your voice goes to the Experiential gateway to be transcribed.");
    expect(await phases()).toContain("Checking call availability");

    // A minute and a bit of silence later the call has ended, with a notice and a row in the chat.
    await page.clock.fastForward(61_000);
    await expect(bar).toHaveCount(0, { timeout: 10_000 });
    await expect(page.locator(".ui-toast").filter({ hasText: "Ended after 1 minute of silence" })).toHaveCount(1);
    const row = page.getByRole("button", { name: /^Call with Nova, \d+:\d\d\. Ended after 1 minute of silence$/ });
    await expect(row).toBeVisible();
    await row.click();
    await expect(page.getByRole("dialog", { name: "Call with Nova" })).toContainText("Ended after 1 minute of silence");
  });
});

test("Crew call: from the message box's + menu; a voice note stays paused during it; typed messages are read aloud unless the setting is off", async () => {
  test.setTimeout(150_000);
  await withCall(SILENCE, [], async (page, gateway, app) => {
    const input = page.getByRole("textbox", { name: "Message" });
    gateway.script([{ calls: [{ name: "send_voice_note", arguments: { text: "The build is green." } }] }, { text: "Sent you a note." }]);
    await input.fill("How did it go?");
    await input.press("Enter");
    const note = page.getByRole("region", { name: "Voice note" });
    await expect(note.getByRole("button", { name: "Play voice note" })).toBeEnabled({ timeout: 30_000 });
    await expect(page.getByText("Sent you a note.")).toBeVisible({ timeout: 30_000 });

    // The "+" menu calls the open bot.
    await composerAction(page, "Call Nova");
    const bar = page.getByRole("region", { name: "Call with Nova" });
    await expect(bar).toContainText("Listening", { timeout: 15_000 });

    // A voice note does not play over the call.
    await note.getByRole("button", { name: "Play voice note" }).click();
    await expect(note.getByRole("status")).toHaveText("Voice notes can't play during a call.");
    expect(await note.locator("audio").evaluate((element: HTMLAudioElement) => element.paused)).toBe(true);

    // A typed message's reply is read aloud on the call.
    gateway.script([{ text: "Typed reply one." }]);
    await input.fill("A typed question");
    await input.press("Enter");
    await expect.poll(() => spoken(gateway), { timeout: 30_000 }).toContain("Typed reply one.");

    // Read replies to typed messages off: the next typed reply stays silent.
    await bar.getByRole("button", { name: "Hang up on Nova" }).click();
    const dialog = await openAppSettings(app, page, "Voice and media");
    await dialog.getByRole("switch", { name: "Read replies to typed messages" }).click();
    await expect(dialog.getByRole("switch", { name: "Read replies to typed messages" })).not.toBeChecked();
    await page.keyboard.press("Escape");
    await page.getByRole("button", { name: "Call Nova" }).click();
    await expect(bar).toContainText("Listening", { timeout: 15_000 });
    gateway.script([{ text: "Typed reply two." }]);
    await input.fill("Another typed question");
    await input.press("Enter");
    await expect(page.getByTestId("rich-markdown").getByText("Typed reply two.")).toBeVisible({ timeout: 30_000 });
    await page.waitForTimeout(2_000);
    expect(spoken(gateway)).not.toContain("Typed reply two.");
    await bar.getByRole("button", { name: "Hang up on Nova" }).click();
  });
});

test("Crew call: a spoken answer picks the question's option, and a login request is sent to the chat, never said", async () => {
  test.setTimeout(150_000);
  const heard = ["Should we release today", "ship", "Sign in to the dashboard"];
  await withCall(SPEECH_CLIP, heard, async (page, gateway) => {
    gateway.script([
      { calls: [{ name: "ask_user", arguments: { question: "Ship now or wait?", options: ["Ship", "Wait"] } }] },
      { text: "Shipping it now." },
      { calls: [{ name: "request_login", arguments: { site: "https://dashboard.example.com", why: "to read the numbers" } }] },
    ]);
    await page.getByRole("button", { name: "Call Nova" }).click();
    // The question is read with its choices; saying "ship" answers with the option, as a click on it would.
    await expect.poll(() => spoken(gateway), { timeout: 40_000 }).toContainEqual(expect.stringContaining("You can say: Ship, Wait."));
    await expect(page.getByRole("region", { name: "Answered question" })).toBeVisible({ timeout: 40_000 });
    await expect(page.locator(".crew-msg-user .crew-bubble").filter({ hasText: /^Ship$/ })).toHaveCount(1);
    await expect.poll(() => spoken(gateway), { timeout: 30_000 }).toContain("Shipping it now.");
    // A login the bot needs is entered on the chat's card: the call says so and reads nothing of it.
    await expect.poll(() => spoken(gateway), { timeout: 40_000 }).toContain("Nova needs something only you can enter. Fill it in the chat; it is never said aloud.");
    await allowIfAsked(page);
    await page.getByRole("region", { name: "Call with Nova" }).getByRole("button", { name: "Hang up on Nova" }).click();
  });
});

test("Crew call: a channel call says how to direct a turn, shows the group's states, and \"everyone\" addresses every member", async () => {
  test.setTimeout(150_000);
  const heard = ["Everyone, status please"];
  await withCall(SPEECH_CLIP, heard, async (page, gateway) => {
    await page.evaluate(() => window.desktop.crew.invoke("rooms", "setRouting", { enabled: false }));
    const team = await page.evaluate(async () => {
      const roster = await window.desktop.crew.roster();
      const channel = roster.channels.find((entry) => entry.name === "Launch team")!;
      return roster.bots.filter((bot) => [channel.leadId, ...channel.memberIds].includes(bot.id)).map((bot) => bot.name);
    });
    const phases = await recordPhases(page);
    gateway.script([{ text: "All green." }]);
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true }).click();
    await page.getByRole("button", { name: "Launch team menu", exact: true }).click();
    await page.getByRole("menuitem", { name: "Call Launch team" }).click();
    await expect.poll(() => spoken(gateway)[0] ?? "", { timeout: 30_000 }).toBe(`Say a member's name, ${team.join(", ")}, or say everyone.`);
    const bubble = page.locator(".crew-msg-user .crew-bubble").filter({ hasText: "status please" });
    await expect(bubble).toBeVisible({ timeout: 40_000 });
    for (const name of team) await expect(bubble).toContainText(new RegExp(`@${name}`, "i"));
    await expect(bubble).not.toContainText("Everyone,");
    await expect.poll(phases, { timeout: 30_000 }).toEqual(expect.arrayContaining(["Bringing the group in", expect.stringMatching(/ is working$/)]));
    await page.getByRole("region", { name: "Call with Launch team" }).getByRole("button", { name: "Hang up on Launch team" }).click();
  });
});
