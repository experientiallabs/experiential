import type { CrewChat } from "../../../shared.js";
import type { ElementInfo, Modifier, NativeHelper } from "../native/index.js";
import { onModifierHold, onModifierTaps } from "../native/index.js";
import type { FrameRecord } from "./frames.js";
import { displaysOf, type CapturedFrame, type ComputerDriver, type DisplayInfo, type Point } from "./types.js";

/** Hold these from any app to point at the screen and ask the open bot. */
export const POINT_KEYS: readonly Modifier[] = ["control", "option"];
/** Tap this three times to start or stop a show-and-tell recording. */
export const RECORD_KEY: Modifier = "control";
const TRAIL_MS = 80;
const RECORD_EVERY_MS = 1000;
/** A recording stops by itself after this many pictures (two minutes). */
export const RECORD_LIMIT = 120;
/** Movement under this many points while held is a spot, not a trail. */
const SPOT_POINTS = 12;

/** The chat a capture goes to: the one open in the app. */
export interface FocusedChat { chat: CrewChat; conversationId: string; name: string }
import type { PointerBox, PointerBoxOptions, ScreenRecording } from "./platform.js";

export interface PointAnywhereDeps {
  helper: Pick<NativeHelper, "onFlags" | "start" | "pointer" | "element" | "permissions">;
  driver(): ComputerDriver;
  focused(): FocusedChat | null;
  pointerBox(options: PointerBoxOptions): PointerBox;
  /** Shows the chat's reply in the box as it streams. */
  follow(target: FocusedChat, box: PointerBox): void;
  save(conversationId: string, frame: CapturedFrame, caption: string): Promise<FrameRecord>;
  /** Sends the question about a frame (and an area of it) to the chat. */
  ask(target: FocusedChat, frame: FrameRecord, region: { x: number; y: number; width: number; height: number } | null, question: string, details: string): Promise<void>;
  /** Sends a recording's pictures (and its video and narration, when recorded) to the chat with what to do with them. */
  sendRecording(target: FocusedChat, frames: FrameRecord[], request: string, media: { video: Buffer; audio: Buffer | null } | null): Promise<void>;
  /** Starts the video (and narration) of a recording, where this computer can. */
  startVideo?(displayId: string | undefined): Promise<ScreenRecording>;
  recordingChanged(on: boolean): void;
  report(problem: string): void;
}

const displayAt = (displays: DisplayInfo[], at: Point) =>
  displays.find((entry) => at.x >= entry.x && at.x < entry.x + entry.width && at.y >= entry.y && at.y < entry.y + entry.height) ?? displays.find((entry) => entry.primary) ?? displays[0]!;

/** Words for what the user pointed at: "a button named Send in Mail". */
export function describeElement(element: ElementInfo | null): string {
  if (!element || (!element.role && !element.name)) return "";
  const what = [element.role ? `a ${element.role}` : "something", element.name ? `named "${element.name}"` : "", element.app ? `in ${element.app}` : ""].filter(Boolean).join(" ");
  return ` The pointer was on ${what}${element.value ? ` showing "${element.value}"` : ""}.`;
}

/**
 * Point and ask from any app (hold ⌃⌥: a spot, or move while holding for a trail) and show and tell
 * (triple-tap ⌃ to record what you do, again to stop). Both capture before the app comes forward,
 * so the picture shows the user's own window, and both go to the chat open in the app.
 */
export class PointAnywhere {
  private offHold: (() => void) | null = null;
  private offTaps: (() => void) | null = null;
  private trail: Point[] = [];
  private trailTimer: ReturnType<typeof setInterval> | null = null;
  private capture: Promise<{ frame: CapturedFrame; display: DisplayInfo } | null> | null = null;
  private recording: { target: FocusedChat; frames: FrameRecord[]; timer: ReturnType<typeof setInterval>; busy: boolean; video: Promise<ScreenRecording | null> } | null = null;
  constructor(private readonly deps: PointAnywhereDeps) {}

  get isRecording(): boolean { return this.recording !== null; }

  setPointing(on: boolean): void {
    if (on && !this.offHold) this.offHold = onModifierHold(this.deps.helper as NativeHelper, POINT_KEYS, { down: () => void this.down(), up: () => void this.up() }, { holdMs: 250 });
    if (!on && this.offHold) { this.offHold(); this.offHold = null; }
  }
  setShowAndTell(on: boolean): void {
    if (on && !this.offTaps) this.offTaps = onModifierTaps(this.deps.helper as NativeHelper, RECORD_KEY, 3, () => void (this.recording ? this.stopRecording() : this.startRecording()));
    if (!on && this.offTaps) { this.offTaps(); this.offTaps = null; if (this.recording) void this.stopRecording(); }
  }

  /**
   * "Point at something" from the app menu: after `delayMs` (time to move the pointer onto the thing),
   * the spot under the pointer is taken as if the keys were held and let go there.
   */
  async pointAt(delayMs = 3000, wait: (ms: number) => Promise<void> = (ms) => new Promise((resolve) => setTimeout(resolve, ms))): Promise<void> {
    if (this.trailTimer || this.capture) return;
    await wait(delayMs);
    await this.down();
    await this.up();
  }

  private async down(): Promise<void> {
    try {
      const at = await this.deps.helper.pointer();
      // Without the two permissions a capture is empty and the element unknown: say so beside the pointer.
      const allowed = await this.deps.helper.permissions().catch(() => ({ accessibility: false, screen: false }));
      if (!allowed.screen || !allowed.accessibility) {
        this.trail = [];
        this.deps.pointerBox({ at, title: "exp-code needs your permission", placeholder: "", note: `Allow ${[!allowed.screen ? "Screen Recording" : "", !allowed.accessibility ? "Accessibility" : ""].filter(Boolean).join(" and ")} in System Settings.` });
        return;
      }
      this.trail = [at];
      const driver = this.deps.driver();
      const display = displayAt(displaysOf(driver), at);
      this.capture = driver.capture(1280, "jpeg", AbortSignal.timeout(10_000), display.id).then((frame) => ({ frame, display }), (error: Error) => { this.deps.report(error.message); return null; });
      this.trailTimer = setInterval(() => { void this.deps.helper.pointer().then((point) => this.trail.push(point), () => {}); }, TRAIL_MS);
    } catch (error) { this.deps.report((error as Error).message); }
  }

  private async up(): Promise<void> {
    if (this.trailTimer) clearInterval(this.trailTimer);
    this.trailTimer = null;
    const captured = await this.capture;
    this.capture = null;
    const trail = this.trail;
    if (!captured || !trail.length) return;
    const end = trail.at(-1)!;
    const target = this.deps.focused();
    if (!target) {
      this.deps.pointerBox({ at: end, title: "There is no bot here to ask yet", placeholder: "", note: "Open a bot in exp-code first." });
      return;
    }
    const { frame, display } = captured;
    const xs = trail.map((point) => point.x), ys = trail.map((point) => point.y);
    const bounds = { x: Math.min(...xs), y: Math.min(...ys), width: Math.max(...xs) - Math.min(...xs), height: Math.max(...ys) - Math.min(...ys) };
    const spot = bounds.width < SPOT_POINTS && bounds.height < SPOT_POINTS;
    const scale = frame.width / display.width;
    const pad = spot ? 0 : 24;
    const region = { x: Math.max(0, (bounds.x - display.x - pad) * scale), y: Math.max(0, (bounds.y - display.y - pad) * scale),
      width: spot ? 0 : (bounds.width + pad * 2) * scale, height: spot ? 0 : (bounds.height + pad * 2) * scale };
    const element = await this.deps.helper.element(trail[0]!.x, trail[0]!.y).catch(() => null);
    const record = await this.deps.save(target.conversationId, frame, spot ? "The spot you pointed at" : "The trail you drew");
    const box = this.deps.pointerBox({ at: end, title: `Ask ${target.name}`, placeholder: spot ? "What about this?" : "What about this part?", note: spot ? "A spot" : "A trail" });
    const question = await box.answer;
    if (!question?.trim()) { box.close(); return; }
    box.update({ status: "Sending", text: "" });
    const kind = spot ? "" : ` I moved the pointer across it (${trail.length} points).`;
    try {
      await this.deps.ask(target, record, region, question.trim(), `${describeElement(element)}${kind}`);
      this.deps.follow(target, box);
    } catch (error) { box.update({ status: (error as Error).message, done: true, actions: [["Close", "close"]] }); }
  }

  startRecording(): void {
    if (this.recording) return;
    const target = this.deps.focused();
    if (!target) { this.deps.report("Open a bot in exp-code, then record."); return; }
    const video = this.deps.startVideo ? this.deps.startVideo(undefined).catch((error: Error) => { this.deps.report(error.message); return null; }) : Promise.resolve(null);
    const recording = { target, frames: [] as FrameRecord[], busy: false, timer: setInterval(() => void this.snap(), RECORD_EVERY_MS), video };
    this.recording = recording;
    this.deps.recordingChanged(true);
    void this.snap();
  }
  private async snap(): Promise<void> {
    const recording = this.recording;
    if (!recording || recording.busy) return;
    recording.busy = true;
    try {
      const at = await this.deps.helper.pointer().catch(() => null);
      const driver = this.deps.driver();
      const display = at ? displayAt(displaysOf(driver), at) : undefined;
      const frame = await driver.capture(1280, "jpeg", AbortSignal.timeout(10_000), display?.id);
      if (this.recording !== recording) return;
      const record = await this.deps.save(recording.target.conversationId, frame, `Recording, step ${recording.frames.length + 1}`);
      if (!recording.frames.some((entry) => entry.id === record.id)) recording.frames.push(record);
      if (recording.frames.length >= RECORD_LIMIT) void this.stopRecording();
    } catch (error) { this.deps.report((error as Error).message); void this.stopRecording(); }
    finally { recording.busy = false; }
  }
  /** Stops; with `request` (asked in the app) it sends at once, else a box beside the pointer asks. */
  async stopRecording(request?: string): Promise<void> {
    const recording = this.recording;
    if (!recording) return;
    clearInterval(recording.timer);
    this.recording = null;
    this.deps.recordingChanged(false);
    const media = await (await recording.video)?.stop().catch((error: Error) => { this.deps.report(error.message); return null; }) ?? null;
    if (!recording.frames.length) return;
    if (request?.trim()) {
      await this.deps.sendRecording(recording.target, recording.frames, request.trim(), media).catch((error: Error) => this.deps.report(error.message));
      return;
    }
    const at = await this.deps.helper.pointer().catch(() => ({ x: 0, y: 0 }));
    const box = this.deps.pointerBox({ at, title: `What should ${recording.target.name} do with this?`, placeholder: "Do what I did for every row", note: `${recording.frames.length} pictures` });
    const asked = await box.answer;
    if (!asked?.trim()) { box.close(); return; }
    box.update({ status: "Sending", text: "" });
    try {
      await this.deps.sendRecording(recording.target, recording.frames, asked.trim(), media);
      this.deps.follow(recording.target, box);
    } catch (error) { box.update({ status: (error as Error).message, done: true, actions: [["Close", "close"]] }); }
  }
  stop(): void { this.setPointing(false); this.setShowAndTell(false); }
}

/** Stands in for the native helper where there is none: no held keys, no pointer. Recording still works. */
export const NO_HELPER: PointAnywhereDeps["helper"] = {
  onFlags: () => () => {},
  start: async () => { throw new Error("This computer has no native helper."); },
  pointer: async () => { throw new Error("This computer has no native helper."); },
  element: async () => ({}),
  permissions: async () => ({ accessibility: false, screen: false }),
};
