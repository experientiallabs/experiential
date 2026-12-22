import { ARCHIVE, expandArchive } from "./skills-archive.js";
import type { IncomingFile, LeftOut } from "./skills-import.js";

/**
 * A skill from a link (owner decision O-2): fetched here, in the main process, with the same limits
 * as a local import (one file at most 16 MB, 64 MB in all, 50 files, the same kinds of file), and
 * then imported like a picked file: instructions only, off until the person reviews it. A link is
 * an https address (plain http only on this computer), a GitHub file or folder page, or
 * `owner/repo` for a GitHub repository. Nothing runs; nothing is fetched again later.
 */

const FILE_BYTES = 16 * 1024 * 1024;
const TOTAL_BYTES = 4 * FILE_BYTES;
const MAX_FILES = 50;
const MAX_DEPTH = 3;
const TIMEOUT_MS = 20_000;
/** What a fetched file may be (a skill's text, its references, an archive). */
const KINDS = /\.(?:md|markdown|txt|json|ya?ml|zip|skill)$/i;

export type SkillLink =
  | { kind: "file"; url: string; name: string }
  | { kind: "github"; owner: string; repo: string; ref?: string; path: string };

const SEGMENT = /^[A-Za-z0-9_.-]+$/;
/** Reads a pasted link; null when the text is not one. Throws for a link that is never fetched. */
export function skillLink(text: string): SkillLink | null {
  const value = text.trim();
  const short = /^([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)$/.exec(value);
  if (short && !value.includes("..")) return { kind: "github", owner: short[1]!, repo: short[2]!, path: "" };
  if (!/^https?:\/\//i.test(value)) return null;
  let url: URL;
  try { url = new URL(value); } catch { throw new Error("This link is not a web address."); }
  const local = url.hostname === "localhost" || url.hostname === "127.0.0.1" || url.hostname === "[::1]";
  if (url.protocol !== "https:" && !(url.protocol === "http:" && local)) throw new Error("Only https links are fetched.");
  if (url.username || url.password) throw new Error("Links with a sign-in in them are not fetched.");
  if (url.hostname === "github.com") {
    const [owner, repo, kind, ref, ...rest] = url.pathname.split("/").filter(Boolean).map(decodeURIComponent);
    if (!owner || !repo || !SEGMENT.test(owner) || !SEGMENT.test(repo.replace(/\.git$/, ""))) throw new Error("This GitHub link names no repository.");
    const path = rest.join("/");
    if (kind === "blob" && ref) return { kind: "file", url: `https://raw.githubusercontent.com/${owner}/${repo}/${encodeURIComponent(ref)}/${rest.map(encodeURIComponent).join("/")}`, name: rest.at(-1) ?? "SKILL.md" };
    return { kind: "github", owner, repo: repo.replace(/\.git$/, ""), ...(kind === "tree" && ref ? { ref } : {}), path: kind === "tree" ? path : "" };
  }
  return { kind: "file", url: url.toString(), name: decodeURIComponent(url.pathname.split("/").filter(Boolean).at(-1) ?? "SKILL.md") };
}

type Fetch = typeof fetch;
interface Budget { files: number; bytes: number }

async function getBytes(fetcher: Fetch, url: string, budget: Budget): Promise<Buffer> {
  const response = await fetcher(url, { redirect: "follow", signal: AbortSignal.timeout(TIMEOUT_MS), headers: { "user-agent": "exp-code-crew" } });
  if (!response.ok) throw new Error(`The link answered ${response.status}.`);
  const declared = Number(response.headers.get("content-length") ?? 0);
  if (declared > FILE_BYTES) throw new Error("The file is larger than 16 MB.");
  const bytes = Buffer.from(await response.arrayBuffer());
  if (bytes.byteLength > FILE_BYTES) throw new Error("The file is larger than 16 MB.");
  budget.bytes += bytes.byteLength; budget.files += 1;
  if (budget.bytes > TOTAL_BYTES) throw new Error("The skill is larger than 64 MB in all.");
  return bytes;
}

/** One fetched file: an archive is read in memory, anything else is its text. */
function asFiles(path: string, bytes: Buffer): { files: IncomingFile[]; leftOut: LeftOut[] } {
  if (ARCHIVE.test(path)) return expandArchive(path.split("/").at(-1)!, bytes);
  return { files: [{ path, text: new TextDecoder().decode(bytes) }], leftOut: [] };
}

interface Listed { type: string; name: string; path: string; size: number; download_url: string | null }

/** Fetches a skill link's files. `fetcher` is the global fetch by default (tests pass their own). */
export async function fetchSkillLink(link: SkillLink, fetcher: Fetch = fetch): Promise<{ files: IncomingFile[]; leftOut: LeftOut[]; source: string }> {
  const budget: Budget = { files: 0, bytes: 0 };
  if (link.kind === "file") {
    // A page that is not a skill file (an HTML page) is refused before it is read.
    if (!KINDS.test(link.name)) throw new Error("Link a SKILL.md, a Markdown file, or a .zip or .skill archive.");
    const { files, leftOut } = asFiles(link.name, await getBytes(fetcher, link.url, budget));
    return { files, leftOut, source: link.url };
  }
  const files: IncomingFile[] = [];
  const leftOut: LeftOut[] = [];
  const base = link.path.replace(/\/+$/, "");
  const walk = async (path: string, depth: number): Promise<void> => {
    const api = `https://api.github.com/repos/${link.owner}/${link.repo}/contents/${path.split("/").filter(Boolean).map(encodeURIComponent).join("/")}${link.ref ? `?ref=${encodeURIComponent(link.ref)}` : ""}`;
    const listing = JSON.parse((await getBytes(fetcher, api, { files: 0, bytes: 0 })).toString("utf8")) as Listed[] | Listed;
    for (const entry of Array.isArray(listing) ? listing : [listing]) {
      const relative = base ? entry.path.slice(base.length).replace(/^\//, "") : entry.path;
      if (entry.type === "dir") { if (depth < MAX_DEPTH) await walk(entry.path, depth + 1); else leftOut.push({ path: relative, reason: "too deep" }); continue; }
      if (entry.type !== "file" || !entry.download_url) continue;
      if (!KINDS.test(entry.name)) { leftOut.push({ path: relative || entry.name, reason: "not a skill file" }); continue; }
      if (entry.size > FILE_BYTES) { leftOut.push({ path: relative || entry.name, reason: "too large" }); continue; }
      if (budget.files >= MAX_FILES) { leftOut.push({ path: relative || entry.name, reason: "too many files" }); continue; }
      const fetched = asFiles(relative || entry.name, await getBytes(fetcher, entry.download_url, budget));
      files.push(...fetched.files); leftOut.push(...fetched.leftOut);
    }
  };
  await walk(base, 0);
  return { files, leftOut, source: `github.com/${link.owner}/${link.repo}${link.path ? `/${link.path}` : ""}` };
}
