import { readdir, readFile } from "node:fs/promises";
import { join, relative } from "node:path";
import { expect, it } from "vitest";

/**
 * B1: the window session refuses clipboard writes (main/index.ts denies every permission but the
 * microphone), so a Crew copy goes through the app: `window.desktop.copyText` for text, the chat
 * part's `copyImage` for pictures. Reading the clipboard for a paste is allowed.
 */
async function sources(directory: string): Promise<string[]> {
  const found: string[] = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) found.push(...await sources(path));
    else if (/\.tsx?$/.test(entry.name) && !/\.test\.tsx?$/.test(entry.name)) found.push(path);
  }
  return found;
}

it("no Crew renderer file writes the clipboard through navigator.clipboard", async () => {
  const offenders: string[] = [];
  for (const path of await sources(__dirname)) {
    const text = await readFile(path, "utf8");
    if (/navigator\s*\.\s*clipboard\s*\??\s*\.\s*write/.test(text) || /new\s+ClipboardItem\b/.test(text)) offenders.push(relative(__dirname, path));
  }
  expect(offenders).toEqual([]);
});
