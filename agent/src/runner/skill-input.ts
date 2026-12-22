/**
 * `/skill:name text` with a skill whose instructions say `{input}`: the text goes where the skill
 * asks for it instead of after the skill. Expanded here in the same `<skill>` block Pi writes, so the
 * transcript reads the same; any other skill command is left to Pi, which appends the text.
 */

import { readFileSync } from "node:fs";
import { stripFrontmatter } from "@earendil-works/pi-coding-agent";

const INPUT = "{input}";

/** The prompt with a skill command's text put in place of `{input}`; unchanged when nothing asks for it. */
export function withSkillInput(text: string, skills: readonly { name: string; filePath: string; baseDir: string }[]): string {
  const match = /^\/skill:(\S+)(?:\s+([\s\S]*))?$/.exec(text);
  if (!match) return text;
  const skill = skills.find((entry) => entry.name === match[1]);
  if (!skill) return text;
  let body: string;
  try { body = stripFrontmatter(readFileSync(skill.filePath, "utf8")).trim(); } catch { return text; }
  if (!body.includes(INPUT)) return text;
  const input = (match[2] ?? "").trim();
  return `<skill name="${skill.name}" location="${skill.filePath}">\nReferences are relative to ${skill.baseDir}.\n\n${body.split(INPUT).join(input)}\n</skill>`;
}
