/**
 * The saved default subagent model: `subagentModel` in exp-code's settings file
 * (`~/.exp-code/agent/settings.json`), next to the model and reasoning level exp-code remembers
 * for the parent session. `/subagent-model` reads and writes it.
 *
 * Pi keeps its own fields in the same file. It writes only the fields it changed onto the file as
 * it stands (settings-manager.js), so a field it does not know survives its saves; this module
 * likewise reads the file, sets or removes one field, and writes it back.
 */

import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";

/** The settings field the default subagent model is saved under. */
export const SUBAGENT_MODEL_SETTING = "subagentModel";

function settingsPath(agentDir: string): string {
  return join(agentDir, "settings.json");
}

function readSettings(agentDir: string): Record<string, unknown> {
  try {
    const parsed: unknown = JSON.parse(readFileSync(settingsPath(agentDir), "utf8"));
    return parsed !== null && typeof parsed === "object" && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

/** The saved default subagent model, if one is set. */
export function readSubagentModelSetting(agentDir: string): string | undefined {
  const value = readSettings(agentDir)[SUBAGENT_MODEL_SETTING];
  return typeof value === "string" && value.trim() !== "" ? value.trim() : undefined;
}

/** Save the default subagent model, or clear it with undefined. */
export function writeSubagentModelSetting(agentDir: string, model: string | undefined): void {
  let raw: string | undefined;
  try {
    raw = readFileSync(settingsPath(agentDir), "utf8");
  } catch {
    raw = undefined;
  }
  // A file that exists but is not a JSON object is the user's to fix; never overwrite it.
  if (raw !== undefined) {
    const parsed: unknown = JSON.parse(raw);
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error(`${settingsPath(agentDir)} is not a JSON object.`);
  }
  const settings = readSettings(agentDir);
  if (model === undefined) delete settings[SUBAGENT_MODEL_SETTING];
  else settings[SUBAGENT_MODEL_SETTING] = model;
  mkdirSync(agentDir, { recursive: true });
  const temp = `${settingsPath(agentDir)}.${process.pid}.tmp`;
  writeFileSync(temp, `${JSON.stringify(settings, null, 2)}\n`);
  renameSync(temp, settingsPath(agentDir));
}
