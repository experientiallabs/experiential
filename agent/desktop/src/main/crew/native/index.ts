import { existsSync } from "node:fs";
import { isAbsolute, join } from "node:path";
import { NativeHelper } from "./helper.js";

export { NativeHelper, MODIFIERS, type ElementInfo, type HelperPermissions, type HelperState, type HelperStatus, type Modifier, type NativeHelperOptions } from "./helper.js";
export { onModifierHold, onModifierTaps, type HoldCallbacks, type HoldOptions } from "./modifier-hold.js";

/** The helper binary scripts/build.mjs builds on macOS, beside the app's main script. */
export function helperPath(appDirectory: string, platform: NodeJS.Platform = process.platform): string | null {
  if (platform !== "darwin") return null;
  const path = join(appDirectory, "native", "crew-helper");
  return existsSync(path) ? path : null;
}

let shared: NativeHelper | null = null;
/** The app's one native helper. Features share it; it starts on first use. */
export function nativeHelper(appDirectory = __dirname): NativeHelper {
  const chosen = process.env.EXP_CODE_DESKTOP_NATIVE_HELPER;
  // A test run (headless) may name a stand-in helper by its absolute path; "off" means none.
  const path = chosen === "off" ? null : chosen && isAbsolute(chosen) && process.env.EXP_CODE_DESKTOP_HEADLESS === "1" ? chosen : helperPath(appDirectory);
  return shared ??= new NativeHelper({ path });
}
