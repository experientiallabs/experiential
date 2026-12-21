/**
 * Before 0.2.1 the macOS bundle was `exp-code.app` (and earlier `EXP Code.app`). A newer
 * `Exp Desktop.app` lands beside it instead of replacing it, so the app mentions the old bundle
 * once. It never moves or deletes it.
 */
import { readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";

/** Bundle file names that earlier releases installed on macOS. */
export const LEGACY_BUNDLE_NAMES = ["exp-code.app", "EXP Code.app"] as const;
/** Every release, old and new, uses this bundle identifier. */
const BUNDLE_ID = "ai.experientiallabs.exp-code";
/** Written to the profile when the hint is shown, so it is shown once. */
export const LEGACY_HINT_MARKER = "legacy-app-hint.json";

export interface LegacyBundleSearch {
  /** Folders to look in, such as `/Applications` and `~/Applications`. */
  applicationFolders: readonly string[];
  /** The running bundle, which is never reported. */
  currentBundle: string;
  /** The profile folder that records the hint was shown. */
  dataDirectory: string;
}

async function exists(path: string): Promise<boolean> {
  return readFile(path).then(() => true, () => false);
}

async function isOurBundle(bundle: string): Promise<boolean> {
  const plist = await readFile(join(bundle, "Contents/Info.plist"), "utf8").catch(() => "");
  return new RegExp(`<key>CFBundleIdentifier</key>\\s*<string>${BUNDLE_ID.replaceAll(".", "\\.")}</string>`).test(plist);
}

/** The running macOS bundle for an executable at `<bundle>/Contents/MacOS/<name>`. */
export function bundleOf(executable: string): string {
  return resolve(executable, "../../..");
}

/**
 * Returns an earlier release's bundle to mention, or null once the hint was shown in this profile
 * (`markLegacyHintShown`). The running bundle is skipped case-insensitively, as macOS disks
 * usually compare names that way.
 */
export async function legacyBundleToMention(search: LegacyBundleSearch): Promise<string | null> {
  const marker = join(search.dataDirectory, LEGACY_HINT_MARKER);
  if (await exists(marker)) return null;
  for (const folder of search.applicationFolders) {
    for (const name of LEGACY_BUNDLE_NAMES) {
      const bundle = join(folder, name);
      if (resolve(bundle).toLowerCase() === resolve(search.currentBundle).toLowerCase() || !await isOurBundle(bundle)) continue;
      return bundle;
    }
  }
  return null;
}

/** Records in the profile that the hint about `bundle` was shown, so it is not shown again. */
export async function markLegacyHintShown(dataDirectory: string, bundle: string): Promise<void> {
  await writeFile(join(dataDirectory, LEGACY_HINT_MARKER), `${JSON.stringify({ bundle, shownAt: new Date().toISOString() })}\n`, { mode: 0o600 });
}
