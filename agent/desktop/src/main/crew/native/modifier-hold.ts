import type { Modifier, NativeHelper } from "./helper.js";

export interface HoldCallbacks {
  /** The keys have been held together for `holdMs`. */
  down(): void;
  /** One of them was released after `down`. */
  up(): void;
}
export interface HoldOptions {
  /** How long the keys must be held before `down` (default 300 ms), so a quick shortcut does not trigger it. */
  holdMs?: number;
  /** Fire only when exactly these modifiers are held (default true): ⌃⌥ does not fire while ⌃⌥⌘ is held. */
  exact?: boolean;
}

/**
 * Calls `down` when the user holds exactly `keys` (from any app) for a moment, and `up` when they
 * let go. Starts the helper. Returns a function that removes the listener. On a platform without
 * the helper, `start` fails and the listener never fires.
 */
export function onModifierHold(helper: NativeHelper, keys: readonly Modifier[], callbacks: HoldCallbacks, options: HoldOptions = {}): () => void {
  const holdMs = options.holdMs ?? 300;
  const exact = options.exact ?? true;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let active = false;
  const matches = (flags: Modifier[]) => keys.every((key) => flags.includes(key)) && (!exact || flags.length === keys.length);
  const off = helper.onFlags((flags) => {
    if (matches(flags)) {
      if (!active && !timer) timer = setTimeout(() => { timer = null; active = true; callbacks.down(); }, holdMs);
      return;
    }
    if (timer) { clearTimeout(timer); timer = null; }
    if (active) { active = false; callbacks.up(); }
  });
  void helper.start().catch(() => {});
  return () => {
    off();
    if (timer) clearTimeout(timer);
    if (active) { active = false; callbacks.up(); }
  };
}

/**
 * Calls `tapped` when one modifier is pressed and released alone `count` times within `windowMs`
 * (triple-tap Control). Each press must be short (under `pressMs`).
 */
export function onModifierTaps(helper: NativeHelper, key: Modifier, count: number, tapped: () => void, { windowMs = 900, pressMs = 250 } = {}): () => void {
  let pressedAt: number | null = null;
  let taps: number[] = [];
  const off = helper.onFlags((flags) => {
    const now = Date.now();
    if (flags.length === 1 && flags[0] === key) { pressedAt ??= now; return; }
    if (pressedAt !== null && flags.length === 0 && now - pressedAt < pressMs) {
      taps = [...taps.filter((at) => now - at < windowMs), now];
      if (taps.length >= count) { taps = []; tapped(); }
    } else if (flags.length) taps = [];
    pressedAt = null;
  });
  void helper.start().catch(() => {});
  return off;
}
