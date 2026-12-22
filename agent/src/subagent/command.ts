/**
 * `/subagent-model [model]`: show or set the model subagents run on when a task names none.
 *
 * With no argument it shows the current default and where it comes from. With a model name (any
 * spelling a task's `model` accepts) it resolves the name against the gateway's listing and saves
 * the slug; `/subagent-model default` clears the setting, so subagents follow
 * `EXP_CODE_SUBAGENT_MODEL` or else the session's own model.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { GATEWAY_PROVIDER_ID } from "../gateway/config.js";
import type { ListedModel } from "../gateway/models.js";
import { resolutionProblem, resolveModelName, SUBAGENT_MODEL_ENV } from "./models.js";
import { readSubagentModelSetting, writeSubagentModelSetting } from "./settings.js";

export interface SubagentModelCommandOptions {
  settingsDir: string;
  listModels: () => Promise<ListedModel[]>;
  env?: NodeJS.ProcessEnv;
}

/** Words that clear the setting. */
const CLEAR_WORDS = new Set(["default", "none", "clear", "reset", "parent", "unset"]);

/** What `/subagent-model` with no argument says. */
export function describeSubagentModel(setting: string | undefined, env: string | undefined, parent: string | undefined): string {
  const current = parent === undefined ? "the session's model" : `the session's model, now ${parent}`;
  const lines = [
    setting !== undefined
      ? `Subagents run on ${setting} (saved with /subagent-model) when a task names no model.`
      : env !== undefined && env.trim() !== ""
        ? `Subagents run on ${env.trim()} (${SUBAGENT_MODEL_ENV}) when a task names no model.`
        : `Subagents run on ${current} when a task names no model.`,
    "Set it with /subagent-model <model> (a slug, display name or short name such as neon); /subagent-model default clears it."
  ];
  return lines.join("\n");
}

/** Run the command; returns the notice and its level. */
export async function runSubagentModelCommand(args: string, options: SubagentModelCommandOptions, parent: string | undefined): Promise<{ text: string; level: "info" | "error" }> {
  const env = options.env ?? process.env;
  const wanted = args.trim();
  if (wanted === "") return { text: describeSubagentModel(readSubagentModelSetting(options.settingsDir), env[SUBAGENT_MODEL_ENV], parent), level: "info" };
  try {
    if (CLEAR_WORDS.has(wanted.toLowerCase())) {
      writeSubagentModelSetting(options.settingsDir, undefined);
      return { text: `Cleared the subagent model. ${describeSubagentModel(undefined, env[SUBAGENT_MODEL_ENV], parent).split("\n")[0]}`, level: "info" };
    }
    let listed: ListedModel[];
    try {
      listed = await options.listModels();
    } catch (error) {
      return { text: `Could not read the gateway's models: ${(error as Error).message}`, level: "error" };
    }
    const resolution = resolveModelName(wanted, listed.map((model) => model.id));
    if (resolution.status !== "resolved") return { text: resolutionProblem(resolution), level: "error" };
    writeSubagentModelSetting(options.settingsDir, resolution.id);
    return { text: `Subagents now run on ${resolution.id} when a task names no model.`, level: "info" };
  } catch (error) {
    return { text: `Could not save the subagent model: ${(error as Error).message}`, level: "error" };
  }
}

export function registerSubagentModelCommand(pi: Pick<ExtensionAPI, "registerCommand">, options: SubagentModelCommandOptions): void {
  pi.registerCommand("subagent-model", {
    description: "Show or set the model subagents run on by default (/subagent-model <model>, or default to clear)",
    handler: async (args, ctx) => {
      const parent = ctx.model?.provider === GATEWAY_PROVIDER_ID ? ctx.model.id : undefined;
      const { text, level } = await runSubagentModelCommand(args, options, parent);
      ctx.ui.notify(text, level);
    }
  });
}
