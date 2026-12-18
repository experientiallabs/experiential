import { constants } from "node:fs";
import { lstat, open, readdir } from "node:fs/promises";
import { basename, join } from "node:path";
import { readBytes } from "../storage.js";
import { MAX_FILE_BYTES, parseCrewFile } from "./share-format.js";

/** One Crew file found in a source, with its text kept for the review. */
export interface FoundCrewFile { label: string; text: string }

const MAX_FOLDER_FILES = 200;
const MAX_REMOTE_FILES = 20;
const FETCH_TIMEOUT_MS = 15_000;

/** Reads one local file: a regular file (not a link) of at most 1 MB. */
export async function readCrewFileText(path: string): Promise<string> {
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const info = await file.stat();
    if (!info.isFile()) throw new Error("Choose a Crew file, not a folder or a device.");
    if (info.size > MAX_FILE_BYTES) throw new Error("Crew files are at most 1 MB.");
    const bytes = await readBytes(file, info.size + 1);
    if (bytes.length > MAX_FILE_BYTES) throw new Error("Crew files are at most 1 MB.");
    return bytes.toString("utf8");
  } finally { await file.close(); }
}

/** The Crew files directly inside a folder (Markdown files whose frontmatter is a Crew file). */
export async function readCrewFolder(path: string): Promise<FoundCrewFile[]> {
  if (!(await lstat(path)).isDirectory()) throw new Error("Choose a folder.");
  const entries = (await readdir(path, { withFileTypes: true })).filter((entry) => entry.isFile() && entry.name.toLowerCase().endsWith(".md"))
    .sort((a, b) => a.name.localeCompare(b.name)).slice(0, MAX_FOLDER_FILES);
  const found: FoundCrewFile[] = [];
  for (const entry of entries) {
    try {
      const text = await readCrewFileText(join(path, entry.name));
      parseCrewFile(text);
      found.push({ label: entry.name, text });
    } catch { /* Other Markdown files in the folder are not Crew files. */ }
  }
  if (!found.length) throw new Error(`${basename(path)} has no Crew files. A Crew file is a .md file whose frontmatter says format: exp-crew.`);
  return found;
}

/** A public GitHub address, as the raw file or the contents listing to fetch. */
export type GitHubSource = { kind: "file" | "folder"; url: string; label: string; owner: string; repo: string; ref?: string; path: string };
const PART = /^[A-Za-z0-9._-]{1,100}$/;

/**
 * Maps a GitHub link to what to fetch. Accepts a file (`github.com/o/r/blob/ref/path.md` or its
 * `raw.githubusercontent.com` form), a folder (`github.com/o/r/tree/ref/path`) and a repository
 * (`github.com/o/r`). Anything else is refused: imports read public GitHub only.
 */
export function gitHubSource(link: string): GitHubSource {
  let url: URL;
  try { url = new URL(link.trim()); } catch { throw new Error("Paste a GitHub link, such as https://github.com/owner/repo/blob/main/team.crew.md."); }
  if (url.protocol !== "https:") throw new Error("GitHub links start with https://.");
  const parts = url.pathname.split("/").filter(Boolean).map(decodeURIComponent);
  const valid = (list: string[]) => list.every((part) => PART.test(part) && part !== "." && part !== "..");
  if (url.hostname === "raw.githubusercontent.com" && parts.length >= 4 && valid(parts)) {
    const [owner, repo, ref, ...path] = parts as [string, string, string, ...string[]];
    return { kind: "file", url: `https://raw.githubusercontent.com/${parts.join("/")}`, label: parts.at(-1)!, owner, repo, ref, path: path.join("/") };
  }
  if (url.hostname !== "github.com" && url.hostname !== "www.github.com") throw new Error("Only public github.com links can be imported.");
  if (parts.length < 2 || !valid(parts)) throw new Error("This GitHub link does not name a repository.");
  const [owner, repo, mode, ref, ...path] = parts as [string, string, string?, string?, ...string[]];
  const name = repo.replace(/\.git$/, "");
  if (mode === "blob" && ref && path.length) return { kind: "file", url: `https://raw.githubusercontent.com/${owner}/${name}/${ref}/${path.join("/")}`, label: path.at(-1)!, owner, repo: name, ref, path: path.join("/") };
  if (mode === undefined || (mode === "tree" && ref)) {
    const query = ref ? `?ref=${encodeURIComponent(ref)}` : "";
    return { kind: "folder", url: `https://api.github.com/repos/${owner}/${name}/contents/${path.map(encodeURIComponent).join("/")}${query}`, label: `${owner}/${name}${path.length ? `/${path.join("/")}` : ""}`,
      owner, repo: name, ...(ref ? { ref } : {}), path: path.join("/") };
  }
  throw new Error("Link to a Crew file, a folder or a repository on GitHub.");
}

type Fetch = (url: string, init: { signal: AbortSignal; headers: Record<string, string>; redirect: "follow" | "error" }) => Promise<Response>;

async function fetchText(url: string, fetcher: Fetch, signal: AbortSignal, accept: string): Promise<string> {
  const response = await fetcher(url, { signal, headers: { accept, "user-agent": "exp-code-crew" }, redirect: "error" });
  if (response.status === 404) throw new Error("GitHub has no public file at this address. Private repositories cannot be imported by link.");
  if (!response.ok) throw new Error(`GitHub answered ${response.status}. Try again later.`);
  return boundedText(response);
}

/** A response's body as text, refused past 1 MB whatever its length header says. */
async function boundedText(response: Response): Promise<string> {
  const length = Number(response.headers.get("content-length") ?? 0);
  if (length > MAX_FILE_BYTES) throw new Error("Crew files are at most 1 MB.");
  const reader = response.body?.getReader();
  if (!reader) return "";
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.length;
    if (size > MAX_FILE_BYTES) { await reader.cancel(); throw new Error("Crew files are at most 1 MB."); }
    chunks.push(value);
  }
  return Buffer.concat(chunks).toString("utf8");
}

/** Reads the Crew files at a public GitHub link: one file, or the Crew files of a folder (up to 20). */
export async function readGitHubCrewFiles(link: string, fetcher: Fetch = fetch, signal?: AbortSignal): Promise<FoundCrewFile[]> {
  const source = gitHubSource(link);
  const timeout = AbortSignal.timeout(FETCH_TIMEOUT_MS);
  const bounded = signal ? AbortSignal.any([signal, timeout]) : timeout;
  if (source.kind === "file") {
    const text = await fetchText(source.url, fetcher, bounded, "text/plain");
    parseCrewFile(text);
    return [{ label: source.label, text }];
  }
  let listing: unknown;
  try { listing = JSON.parse(await fetchText(source.url, fetcher, bounded, "application/vnd.github+json")); }
  catch (error) { throw error instanceof SyntaxError ? new Error("GitHub sent an unexpected folder listing.") : error; }
  if (!Array.isArray(listing)) throw new Error("This GitHub link is a file, not a folder. Link to the file itself.");
  const files = listing.filter((entry): entry is { name: string; download_url: string; type: string } =>
    !!entry && typeof entry === "object" && entry.type === "file" && typeof entry.name === "string" && entry.name.toLowerCase().endsWith(".md")
    && typeof entry.download_url === "string" && entry.download_url.startsWith("https://raw.githubusercontent.com/")).slice(0, MAX_REMOTE_FILES);
  const found: FoundCrewFile[] = [];
  for (const file of files) {
    try {
      const text = await fetchText(file.download_url, fetcher, bounded, "text/plain");
      parseCrewFile(text);
      found.push({ label: file.name, text });
    } catch (error) { if (bounded.aborted) throw error; }
  }
  if (!found.length) throw new Error(`${source.label} has no Crew files.`);
  return found;
}

/**
 * Reads the Crew file at an https address an install link named: a GitHub link reads like the
 * import dialog's, any other address is fetched once (no redirects, at most 1 MB, 15 seconds) and
 * must be a Crew file. The caller checks the address first (`checkedInstallUrl`).
 */
export async function readCrewFileAtUrl(link: string, fetcher: Fetch = fetch, signal?: AbortSignal): Promise<FoundCrewFile[]> {
  const url = new URL(link);
  if (url.protocol !== "https:") throw new Error("Only https links can be installed.");
  if (["github.com", "www.github.com", "raw.githubusercontent.com"].includes(url.hostname)) return readGitHubCrewFiles(link, fetcher, signal);
  const timeout = AbortSignal.timeout(FETCH_TIMEOUT_MS);
  const bounded = signal ? AbortSignal.any([signal, timeout]) : timeout;
  const response = await fetcher(url.href, { signal: bounded, headers: { accept: "text/markdown, text/plain", "user-agent": "exp-code-crew" }, redirect: "error" });
  if (!response.ok) throw new Error(`${url.hostname} answered ${response.status}. Check the link and try again.`);
  const text = await boundedText(response);
  parseCrewFile(text);
  const name = decodeURIComponent(url.pathname.split("/").filter(Boolean).at(-1) ?? url.hostname);
  return [{ label: name.slice(0, 120), text }];
}
