import { parseCrewFile } from "./share-format.js";
import { gitHubSource, type FoundCrewFile } from "./share-sources.js";

/** Calls one tool of the user's GitHub connector (the remote GitHub MCP server's tool names, `github_` prefixed). */
export type GitHubCall = (tool: string, args: Record<string, unknown>) => Promise<string>;

const REPO = /^([A-Za-z0-9-]{1,39})\/([A-Za-z0-9._-]{1,100})$/;
const BRANCH = /^[A-Za-z0-9._/-]{1,200}$/;
const FILE_PATH = /^[A-Za-z0-9._/ -]{1,300}$/;
const MAX_REMOTE_FILES = 20;

/** Where and how to publish a Crew file in the user's own repository. */
export interface PublishRequest {
  /** `owner/name`. */
  repo: string;
  /** The branch to commit to directly, or the base of the pull request. */
  base: string;
  /** Path of the file in the repository. */
  path: string;
  /** Commit on a new branch and open a pull request instead of committing to `base`. */
  pullRequest: boolean;
}
export interface PublishResult { fileUrl: string; pullRequestUrl?: string; branch: string }

/** Checks a publish request typed by the user. */
export function checkedPublish(value: unknown): PublishRequest {
  const request = (value ?? {}) as Partial<PublishRequest>;
  const repo = typeof request.repo === "string" ? request.repo.trim().replace(/^https:\/\/github\.com\//, "").replace(/\.git$|\/$/g, "") : "";
  if (!REPO.test(repo)) throw new Error("Name the repository as owner/name, for example acme/crews.");
  const base = typeof request.base === "string" && request.base.trim() ? request.base.trim() : "main";
  if (!BRANCH.test(base) || base.includes("..")) throw new Error("Use a branch name of letters, digits, dots, dashes and slashes.");
  const path = typeof request.path === "string" ? request.path.trim().replace(/^\/+/, "") : "";
  if (!FILE_PATH.test(path) || path.split("/").some((part) => part === ".." || part === ".") || !path.endsWith(".md")) throw new Error("Use a file path inside the repository ending in .md, for example crews/launch.crew.md.");
  return { repo, base, path, pullRequest: request.pullRequest !== false };
}

/** The first `"key": "value"` string found in a tool's text result (GitHub returns JSON). */
function field(text: string, key: string): string | undefined {
  try {
    const found: string[] = [];
    JSON.parse(text, (name, value) => { if (name === key && typeof value === "string") found.push(value); return value; });
    return found[0];
  } catch { return undefined; }
}

/**
 * Publishes a Crew file to the user's repository through their GitHub connector: on a new branch
 * with a pull request (default), or straight to the base branch. An existing file is updated.
 */
export async function publishToGitHub(markdown: string, request: PublishRequest, slug: string, call: GitHubCall, now = new Date()): Promise<PublishResult> {
  const [owner, repo] = request.repo.split("/") as [string, string];
  const branch = request.pullRequest ? `crew/${slug}-${now.toISOString().slice(0, 16).replace(/[-:T]/g, "")}` : request.base;
  if (request.pullRequest) await call("github_create_branch", { owner, repo, branch, from_branch: request.base });
  let sha: string | undefined;
  try { sha = field(await call("github_get_file_contents", { owner, repo, path: request.path, ref: branch }), "sha"); } catch { sha = undefined; }
  const name = request.path.split("/").at(-1)!;
  const written = await call("github_create_or_update_file", {
    owner, repo, path: request.path, branch, content: markdown, message: sha ? `Update ${name}` : `Add ${name}`, ...(sha ? { sha } : {}),
  });
  const fileUrl = field(written, "html_url") ?? `https://github.com/${owner}/${repo}/blob/${branch}/${request.path}`;
  if (!request.pullRequest) return { fileUrl, branch };
  const opened = await call("github_create_pull_request", { owner, repo, head: branch, base: request.base, title: `Add the Crew file ${name}`, body: "A Crew file exported from Exp Desktop Crew. Import it with Import, or `exp-code crew apply`." });
  const pullRequestUrl = (() => { try { const value = JSON.parse(opened) as { html_url?: unknown }; return typeof value.html_url === "string" ? value.html_url : undefined; } catch { return undefined; } })() ?? field(opened, "html_url");
  return { fileUrl, branch, ...(pullRequestUrl ? { pullRequestUrl } : {}) };
}

/** The page where the user can upload the file by hand. */
export function uploadPageUrl(request: Pick<PublishRequest, "repo" | "base" | "path">): string {
  const folder = request.path.split("/").slice(0, -1).join("/");
  return `https://github.com/${request.repo}/upload/${request.base}${folder ? `/${folder}` : ""}`;
}

/** A file's text from a get_file_contents result: the decoded text, or base64 `content`. */
function fileText(result: string): string {
  if (result.trimStart().startsWith("---")) return result;
  const content = field(result, "content");
  if (content !== undefined) {
    const encoding = field(result, "encoding");
    return encoding === "base64" ? Buffer.from(content.replace(/\s+/g, ""), "base64").toString("utf8") : content;
  }
  // Some servers return the file as text after a short header line.
  const start = result.indexOf("---\n");
  if (start >= 0) return result.slice(start);
  throw new Error("GitHub returned this file in an unexpected shape.");
}

/** Reads Crew files from a private repository the user's GitHub connector can see. */
export async function readPrivateGitHubCrewFiles(link: string, call: GitHubCall): Promise<FoundCrewFile[]> {
  const source = gitHubSource(link);
  const args = { owner: source.owner, repo: source.repo, path: source.path, ...(source.ref ? { ref: source.ref } : {}) };
  const result = await call("github_get_file_contents", args);
  if (source.kind === "file") {
    const text = fileText(result);
    parseCrewFile(text);
    return [{ label: source.label, text }];
  }
  let listing: unknown;
  try { listing = JSON.parse(result); } catch { throw new Error("GitHub returned this folder in an unexpected shape."); }
  const names = (Array.isArray(listing) ? listing : []).flatMap((entry) => entry && typeof entry === "object" && (entry as { type?: unknown }).type === "file"
    && typeof (entry as { path?: unknown }).path === "string" && (entry as { path: string }).path.toLowerCase().endsWith(".md") ? [(entry as { path: string }).path] : []).slice(0, MAX_REMOTE_FILES);
  const found: FoundCrewFile[] = [];
  for (const path of names) {
    try {
      const text = fileText(await call("github_get_file_contents", { ...args, path }));
      parseCrewFile(text);
      found.push({ label: path.split("/").at(-1)!, text });
    } catch { /* Other Markdown files are not Crew files. */ }
  }
  if (!found.length) throw new Error(`${source.label} has no Crew files.`);
  return found;
}
