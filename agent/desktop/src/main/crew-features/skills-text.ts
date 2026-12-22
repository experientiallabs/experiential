import { parse } from "yaml";
import { skillCategory, type SkillDraft } from "../../shared.js";
import { markdown } from "../skills.js";
import type { SkillFacts } from "./skills-store.js";

/**
 * SKILL.md text for the Crew skills feature: parsing pasted or edited text, the reference files a
 * skill carries inside its SKILL.md, and the safety scan shown before a skill is enabled.
 */

export const SKILL_NAME = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const MAX_INSTRUCTIONS = 20_000;
const FILE_PATH = /^(?:[A-Za-z0-9_][A-Za-z0-9._-]{0,63}\/){0,3}[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$/;
const BLOCK = /\n*<!-- file: ([^\n>]+?) -->\n([\s\S]*?)\n<!-- end file -->/g;

export interface SkillFileText { path: string; text: string }

/** A name the libraries accept: lowercase, spaces become hyphens, at most 64 characters. */
export function normalizeName(value: string): string {
  return value.trim().toLowerCase().replace(/[\s_]+/g, "-").replace(/[^a-z0-9-]/g, "").replace(/-+/g, "-").replace(/^-|-$/g, "").slice(0, 64);
}

export function checkName(name: unknown): string {
  if (typeof name !== "string" || name.length > 64 || !SKILL_NAME.test(name)) throw new Error("Use a skill name of up to 64 lowercase letters, numbers and hyphens.");
  return name;
}

/** Checks a draft the way the app's libraries do, so a write never fails halfway through an operation. */
export function checkDraft(draft: SkillDraft): SkillDraft {
  checkName(draft.name);
  const description = typeof draft.description === "string" ? draft.description.trim() : "";
  if (!description || description.length > 1024) throw new Error("Give the skill a one-line description of up to 1,024 characters.");
  const instructions = typeof draft.instructions === "string" ? draft.instructions.trim() : "";
  if (!instructions) throw new Error("Write the skill's instructions.");
  if (instructions.length > MAX_INSTRUCTIONS) throw new Error("A skill's instructions and reference files fit in 20,000 characters.");
  const category = skillCategory(draft.category);
  return { name: draft.name, description, instructions, ...(category && { category }), ...(draft.manualOnly ? { manualOnly: true } : {}) };
}

/** Reads SKILL.md text (frontmatter with name and description, then instructions). */
export function parseSkillText(input: string): SkillDraft {
  const text = input.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  const match = /^---\n([\s\S]*?)\n---(?:\n|$)/.exec(text);
  if (!match) throw new Error("A SKILL.md starts with frontmatter that names the skill and describes it.");
  let metadata: Record<string, unknown> | null;
  try { metadata = parse(match[1]!, { maxAliasCount: 0 }) as Record<string, unknown> | null; } catch { throw new Error("The SKILL.md frontmatter is not valid YAML."); }
  const name = typeof metadata?.name === "string" ? metadata.name : "";
  const category = (metadata?.metadata as Record<string, unknown> | undefined)?.category;
  return checkDraft({ name, description: String(metadata?.description ?? ""), instructions: text.slice(match[0].length),
    ...(skillCategory(category) ? { category: skillCategory(category) } : {}), ...(metadata?.["disable-model-invocation"] === true ? { manualOnly: true } : {}) });
}

export const skillText = (draft: SkillDraft): string => markdown(draft);

export function checkFilePath(path: string): string {
  const clean = path.trim().replace(/^\.\//, "");
  if (!FILE_PATH.test(clean) || clean.split("/").some((part) => part === "." || part === "..") || clean.toLowerCase() === "skill.md") {
    throw new Error("Name the file with a relative path like references/notes.md.");
  }
  return clean;
}

/** A skill as files: SKILL.md (without its reference blocks) first, then each reference file it carries. */
export function skillFiles(draft: SkillDraft): SkillFileText[] {
  const files: SkillFileText[] = [];
  const body = draft.instructions.replace(BLOCK, (_match, path: string, text: string) => { files.push({ path, text }); return ""; }).trim();
  return [{ path: "SKILL.md", text: skillText({ ...draft, instructions: body || draft.instructions }) }, ...files];
}

/** Puts SKILL.md and its reference files back together; the bot reads them all in one file. */
export function joinSkillFiles(main: SkillDraft, references: readonly SkillFileText[]): SkillDraft {
  const body = main.instructions.replace(BLOCK, "").trim();
  const blocks = references.map((file) => `<!-- file: ${checkFilePath(file.path)} -->\n${file.text.replace(/\n<!-- end file -->/g, "\n<!-- end file. -->").trimEnd()}\n<!-- end file -->`);
  return checkDraft({ ...main, instructions: [body, ...blocks].join("\n\n") });
}

const SCANS: readonly [RegExp, string][] = [
  [/\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b/i, "Pipes a download into a shell"],
  [/```(?:bash|sh|shell|zsh|console|powershell|ps1)\b|^\s*(?:\$\s+)?(?:sudo|rm\s+-rf?|chmod|chown|bash\s|sh\s+-c|eval\s|exec\s|osascript|powershell)\b/im, "Runs shell commands"],
  [/\bhttps?:\/\/|\b(?:curl|wget|fetch\(|axios|urllib|requests\.(?:get|post)|http\.request|nc\s+-)/i, "Makes network calls"],
  [/\b(?:passwords?|passwd|api[ _-]?keys?|secrets?|access[ _-]?tokens?|credentials?|private[ _-]?keys?|keychain)\b|~?\/\.(?:ssh|aws|gnupg)\b/i, "Mentions credentials"],
  [/[A-Za-z0-9+/]{200,}={0,2}/, "Contains a long encoded blob"],
  [/[\u200B-\u200F\u202A-\u202E\u2060-\u2064\u2066-\u2069\uFEFF]/, "Contains invisible characters"],
];

/** Plain warnings shown before a skill is enabled. Never a silent rejection: the person decides. */
export function scanWarnings(text: string): string[] {
  return SCANS.filter(([pattern]) => pattern.test(text)).map(([, warning]) => warning);
}

const factText = (value: unknown, max: number) => typeof value === "string" || typeof value === "number" ? String(value).trim().slice(0, max) || undefined : undefined;

/**
 * The facts a SKILL.md frontmatter carries beyond name and description (top level or under
 * `metadata`): version, license, compatibility and tags. Unreadable frontmatter carries none.
 */
export function skillFacts(input: string): SkillFacts {
  const match = /^---\n([\s\S]*?)\n---(?:\n|$)/.exec(input.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n"));
  if (!match) return {};
  let data: Record<string, unknown>;
  try { data = (parse(match[1]!, { maxAliasCount: 0 }) ?? {}) as Record<string, unknown>; } catch { return {}; }
  if (typeof data !== "object" || Array.isArray(data)) return {};
  const nested = (typeof data.metadata === "object" && data.metadata && !Array.isArray(data.metadata) ? data.metadata : {}) as Record<string, unknown>;
  const pick = (key: string) => data[key] ?? nested[key];
  const rawTags = pick("tags");
  const tags = [...new Set((Array.isArray(rawTags) ? rawTags : typeof rawTags === "string" ? rawTags.split(",") : [])
    .map((tag) => factText(tag, 32)?.toLowerCase()).filter((tag): tag is string => !!tag))].slice(0, 12);
  // YAML reads `version: 2.0` as the number 2: a numeric version keeps the text as written.
  const written = /^\s*version:\s*["']?([^"'#\n]+?)["']?\s*$/m.exec(match[1]!)?.[1];
  const version = factText(typeof pick("version") === "number" && written ? written : pick("version"), 32), license = factText(pick("license"), 80), compatibility = factText(pick("compatibility"), 200);
  return { ...(version ? { version } : {}), ...(license ? { license } : {}), ...(compatibility ? { compatibility } : {}), ...(tags.length ? { tags } : {}) };
}
