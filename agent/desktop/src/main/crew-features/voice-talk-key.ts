import { nativeHelper, onModifierHold, type Modifier, type NativeHelper } from "../crew/native/index.js";

/**
 * The talk key from any app: hold Control and Shift. Point and ask holds Control and Option and
 * show and tell taps Control alone, so the three never fire for one another (the hold is exact).
 */
export const TALK_KEYS: readonly Modifier[] = ["control", "shift"];

/**
 * Drives the voice feature's talk key (`talkKeyChanged`) from the native helper's held modifiers,
 * when this computer has the helper and the person switched it on. Without the helper nothing
 * listens globally; the app window's own keys (⌘D to dictate, Control+Option on a call) still work.
 */
export class TalkKeyListener {
  private off: (() => void) | null = null;
  constructor(private readonly changed: (state: "down" | "up") => void, private readonly helper: () => Pick<NativeHelper, "status" | "onFlags" | "start"> = () => nativeHelper()) {}

  /** Whether this computer can listen for the talk key in other apps. */
  available(): boolean { return this.helper().status.status !== "unavailable"; }

  /** Starts or stops listening; a no-op when nothing changed or the helper is missing. */
  apply(on: boolean): void {
    if (on && !this.off && this.available()) {
      this.off = onModifierHold(this.helper() as NativeHelper, TALK_KEYS, { down: () => this.changed("down"), up: () => this.changed("up") }, { holdMs: 300 });
    } else if (!on && this.off) { this.off(); this.off = null; }
  }

  get listening(): boolean { return this.off !== null; }
}
