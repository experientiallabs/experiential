/**
 * The exp-code extension: cowork tools, the cowork prompt section, the document skills, and
 * the Experiential gateway provider.
 *
 * The CLI and the headless runner load the same factory; they differ only in the options (where
 * shell commands run, whether the model list comes from the gateway or the run spec).
 */

import type { BashOperations, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import type { GatewayConfig } from "../gateway/config.js";
import type { RunMediaDefaults } from "../runner/protocol.js";
import { type GatewayProviderOptions, registerGatewayProvider } from "../gateway/provider.js";
import { createMediaTools, type MediaFileOperations } from "../media/index.js";
import { createPlatformTools, tracesSkillDir } from "../platform/index.js";
import { registerSubagentModelCommand } from "../subagent/command.js";
import { createSubagentTool, type SubagentToolOptions } from "../subagent/tool.js";
import { fetchGatewayModels } from "../gateway/models.js";
import { createAskUserTool } from "./ask-user.js";
import { missingCommandsNote } from "./environment.js";
import { addCoworkSection, addDocsSection, withExpCodePreamble } from "./prompt.js";
import { registerUsageCommand } from "../usage/command.js";
import { resolveSkillsDir } from "./skills.js";
import { createTodoTool } from "./todo.js";
import { createWebFetchTool } from "./web-fetch.js";
import { createWebSearchTool } from "./web-search.js";

export interface ExpCodeExtensionOptions {
  /** The gateway to register as a provider; null runs without it (and so without models). */
  gateway: GatewayConfig | null;
  /** Why there is no gateway, shown once in interactive sessions. */
  gatewayProblem?: string;
  /** Provider registration options (listing cache, wire override, fixed model list). */
  provider?: GatewayProviderOptions;
  /** The sandbox account's shell, which `web_fetch` requests then run through; unset fetches in this process. */
  shell?: BashOperations;
  /** Alias `web_search` uses when the session model is not a gateway model. */
  searchModel?: string;
  /** Where bundled skills are written when they are embedded (the runner bundle). */
  skillsRoot?: string;
  /**
   * Register the read-only Experiential platform tools (request log, usage, models, evals) for a
   * hosted gateway. Off unless set: they can read the organization's stored prompts, so a host
   * enables them only where a prompt injection cannot quietly exfiltrate traces (the CLI turns
   * them on, the runner only when asked; see platform/index.ts).
   */
  platformTools?: boolean;
  /**
   * File operations the media tools (generate_image, speak, ...) read inputs and save outputs
   * with; the runner's act as the sandbox account. Defaults to the current user's.
   */
  mediaFiles?: MediaFileOperations;
  /** The working directory the media tools save under; defaults to the session's. */
  mediaCwd?: string;
  /** Default media models and voice for this run (the host's `RunSpec.media`). */
  mediaDefaults?: RunMediaDefaults;
  /**
   * The `subagent` tool (and `/subagent-model` when `settingsDir` is set), on a gateway. Every
   * host turns it on; a subagent's own session leaves it unset, so subagents spawn none.
   */
  subagents?: SubagentsOptions;
}

/** What a host decides about its subagents; the gateway, wire and fetch come from the extension's own options. */
export type SubagentsOptions = Omit<SubagentToolOptions, "host"> & {
  host: Omit<SubagentToolOptions["host"], "gateway" | "wire" | "fetch" | "mediaFiles" | "mediaCwd" | "platformTools">;
};

/** Tool names this extension registers. */
export const EXP_CODE_TOOL_NAMES = ["todo_write", "ask_user", "web_fetch", "web_search", "subagent"] as const;

export function createExpCodeExtension(options: ExpCodeExtensionOptions): ExtensionFactory {
  return async (pi) => {
    pi.registerTool(createTodoTool());
    pi.registerTool(createAskUserTool());
    pi.registerTool(createWebFetchTool({ shell: options.shell }));
    if (options.gateway !== null) {
      pi.registerTool(createWebSearchTool({ gateway: options.gateway, model: options.searchModel, fetch: options.provider?.fetch }));
      await registerGatewayProvider(pi, options.gateway, options.provider);
    }
    // The platform's image, speech, transcription and video models, on a hosted gateway.
    if (options.gateway !== null) {
      for (const tool of createMediaTools(options.gateway, { fetch: options.provider?.fetch, files: options.mediaFiles, cwd: options.mediaCwd, defaults: options.mediaDefaults })) pi.registerTool(tool);
    }
    if (options.gateway !== null && options.subagents !== undefined) {
      const gateway = options.gateway;
      const subagents = options.subagents;
      const listModels = () => fetchGatewayModels(gateway, { fetch: options.provider?.fetch, cacheDir: subagents.cacheDir });
      const host = {
        ...subagents.host,
        gateway,
        wire: options.provider?.wire,
        fetch: options.provider?.fetch,
        shell: subagents.host.shell ?? options.shell,
        mediaFiles: options.mediaFiles,
        mediaCwd: options.mediaCwd,
        platformTools: options.platformTools === true
      };
      pi.registerTool(createSubagentTool(pi, { ...subagents, host, listModels }));
      if (subagents.settingsDir !== undefined) registerSubagentModelCommand(pi, { settingsDir: subagents.settingsDir, listModels, env: subagents.env });
    }
    const platformTools = options.platformTools === true && options.gateway !== null ? createPlatformTools(options.gateway, { fetch: options.provider?.fetch }) : [];
    for (const tool of platformTools) pi.registerTool(tool);
    // Local sessions only: a sandbox account's commands have their own PATH.
    const environmentNote = options.shell === undefined ? missingCommandsNote() : undefined;
    pi.on("before_agent_start", (event) => {
      addCoworkSection(event.systemPromptOptions, environmentNote);
      addDocsSection(event.systemPromptOptions);
    });
    pi.on("resources_discover", (_event, ctx) => {
      // The traces skill describes the platform tools, so it is offered only with them.
      const sources = [() => resolveSkillsDir(options.skillsRoot), ...(platformTools.length > 0 ? [() => tracesSkillDir(options.skillsRoot)] : [])];
      const skillPaths: string[] = [];
      for (const source of sources) {
        // One directory that cannot be written or trusted costs only its own skills.
        try {
          skillPaths.push(source());
        } catch (error) {
          const message = `Some skills are unavailable: ${error instanceof Error ? error.message : String(error)}`;
          if (ctx.hasUI) ctx.ui.notify(message, "warning");
          else console.error(message);
        }
      }
      return { skillPaths };
    });
    const problem = options.gatewayProblem;
    if (options.gateway === null && problem !== undefined) {
      pi.on("session_start", (_event, ctx) => {
        if (ctx.hasUI) ctx.ui.notify(problem, "warning");
      });
    }
    registerUsageCommand(pi, { gateway: options.gateway, fetch: options.provider?.fetch });
  };
}

/**
 * The extension that gives the agent exp-code's name in the system prompt preamble.
 *
 * The upstream preamble is not a replaceable section, so the rendered prompt is replaced, which
 * fixes its text for the turn. Load this factory LAST: a prompt edit from any extension loaded
 * after it would be lost.
 */
export function createIdentityExtension(): ExtensionFactory {
  return (pi) => {
    pi.on("before_agent_start", (event) => {
      const systemPrompt = withExpCodePreamble(event.systemPrompt);
      return systemPrompt === undefined ? undefined : { systemPrompt };
    });
  };
}
