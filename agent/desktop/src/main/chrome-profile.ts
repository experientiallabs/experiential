import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";

function chromeDataDirectory(): string {
  if (process.platform === "darwin") return join(homedir(), "Library", "Application Support", "Google", "Chrome");
  return process.env.CHROME_USER_DATA_DIR || join(process.env.CHROME_CONFIG_HOME || process.env.XDG_CONFIG_HOME || join(homedir(), ".config"), "google-chrome");
}

/** Use Chrome's last active regular profile, including profiles displayed as Work or Personal. */
export async function chromeProfileEndpoint(directory = chromeDataDirectory()): Promise<string> {
  let profile: unknown;
  try {
    profile = JSON.parse(await readFile(join(directory, "Local State"), "utf8")).profile?.last_used;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
  }
  const name = profile ?? "Default";
  if (typeof name !== "string" || !name.trim() || [".", "..", "System Profile", "Guest Profile"].includes(name) || /[/\\\p{Cc}]/u.test(name)) {
    throw new Error("Choose a regular Chrome profile.");
  }
  return "extension://chrome/" + encodeURIComponent(name);
}
