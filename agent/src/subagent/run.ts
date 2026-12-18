/**
 * One subagent: a separate in-process agent session with its own empty context, on its own model,
 * driven to its answer.
 *
 * Why in-process rather than a child process (as the upstream example spawns one): the same
 * module runs in the npm CLI and in the single-file runner bundle (`runner.mjs`) of a sandbox,
 * which is not the CLI, may run tools as another account, and has no `exp-code` on its PATH.
 * An in-process session needs no executable to find, passes no key through a process boundary,
 * starts in milliseconds instead of a second of module loading, gets the parent's exact tool
 * implementations (the sandbox's account-bound file and shell tools, a desktop host's approval
 * check) from the host, and is stopped by aborting it, with nothing to reap.
 *
 * The session is in memory only: no session file, no settings written, an in-memory credential
 * store and model list holding the one gateway model it runs on, with the parent's gateway key,
 * base URL and trace headers. It cannot spawn subagents itself and has no `ask_user` (nobody
 * is there to answer); its other tools are the parent's, narrowed by its agent definition. Tools
 * exp-code and the host register are recreated with the parent's operations (the sandbox
 * account's files and shell, the platform tools when the parent has them); tools from user
 * extensions and MCP servers are not loaded in a subagent.
 */

import { InMemoryCredentialStore } from "@earendil-works/pi-ai";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import {
  type AgentSessionEvent,
  type BashOperations,
  createAgentSession,
  DefaultResourceLoader,
  type ExtensionFactory,
  ModelRuntime,
  SessionManager,
  SettingsManager
} from "@earendil-works/pi-coding-agent";
import type { ThinkingLevel } from "@earendil-works/pi-agent-core";
import { createExpCodeExtension, createIdentityExtension } from "../extension/index.js";
import { GATEWAY_PROVIDER_ID, type GatewayConfig } from "../gateway/config.js";
import type { GatewayWireApi, ListedModel } from "../gateway/models.js";
import type { MediaFileOperations } from "../media/index.js";
import { gatewayProviderConfig, gatewayProviderModels } from "../gateway/provider.js";
import { ASK_LEAD_PROMPT, ASK_LEAD_TOOL, askLeadExtension, type LeadQuestion } from "./ask-lead.js";

/** Tools a subagent never gets, whatever its definition says. */
export const SUBAGENT_EXCLUDED_TOOLS: readonly string[] = ["subagent", "ask_user"];

/** The system prompt section every subagent gets. */
export const SUBAGENT_PROMPT = [
  "## Subagent",
  "",
  "You are a subagent: another agent gave you one task and reads only your final message.",
  "Work on the task with your tools. You cannot talk to the user.",
  "End with a complete, self-contained answer: what you found or did, with file paths and details the other agent needs.",
  "If you cannot finish without an answer only the user can give, stop, say what you did so far, and end your final message with one line `NEEDS INPUT: <your question>`, then, when a sensible default exists, a line `Default: <the answer you would use>`. The other agent asks the user and hands the task back with the answer."
].join("\n");

/** The line a subagent's final answer ends with when it needs the user's answer to finish. */
export const NEEDS_INPUT_MARKER = "NEEDS INPUT:";

/** The question a final answer ends with (`NEEDS INPUT: ...`, then an optional `Default: ...`), if any. */
export function parseNeedsInput(answer: string): { question: string; defaultAnswer?: string } | undefined {
  const lines = answer.trimEnd().split("\n").map((line) => line.trim());
  let end = lines.length - 1;
  let defaultAnswer: string | undefined;
  if (lines[end]?.startsWith("Default:")) {
    defaultAnswer = lines[end]!.slice("Default:".length).trim() || undefined;
    end -= 1;
  }
  const line = lines[end];
  if (line === undefined || !line.startsWith(NEEDS_INPUT_MARKER)) return undefined;
  const question = line.slice(NEEDS_INPUT_MARKER.length).trim();
  if (question === "") return undefined;
  return { question: question.slice(0, 2000), ...(defaultAnswer === undefined ? {} : { defaultAnswer: defaultAnswer.slice(0, 2000) }) };
}

/** What the host gives every subagent of a session. */
export interface SubagentHost {
  gateway: GatewayConfig;
  /** The working directory. */
  cwd: string;
  /** The directory Pi reads global context files (AGENTS.md) from; nothing is written there. */
  agentDir: string;
  /** Force one wire API, as the parent does (EXP_CODE_WIRE, or the runner's Chat Completions). */
  wire?: GatewayWireApi;
  fetch?: typeof globalThis.fetch;
  /** The sandbox account's shell, which `web_fetch` requests run through in the runner; unset fetches in this process. */
  shell?: BashOperations;
  /** File operations of the media tools (the sandbox account's in the runner), as the parent's. */
  mediaFiles?: MediaFileOperations;
  /** The directory the media tools save under, as the parent's. */
  mediaCwd?: string;
  /** Whether the parent has the read-only platform tools; a subagent gets them only then. */
  platformTools?: boolean;
  /**
   * Extensions every subagent loads after exp-code's own: the runner replaces the file and shell
   * tools with the sandbox account's and adds the desktop host's approval check, exactly as for
   * the parent session.
   */
  childExtensions?: ExtensionFactory[];
  /** Model calls one subagent may make before it is stopped. */
  maxTurns: number;
}

/** One subagent to run. */
export interface SubagentSpec {
  task: string;
  model: ListedModel;
  /** The tools it may use. */
  tools: string[];
  /** Its agent definition's instructions, if it runs one. */
  instructions?: string;
  thinkingLevel?: ThinkingLevel;
  /** Whether project-scoped resources (context files) are trusted, as for the parent. */
  projectTrusted: boolean;
  /** It may ask the agent that delegated to it (`ask_lead`); host agents (a desktop app's teammates) can. */
  leadQuestions?: boolean;
}

export interface SubagentUsage {
  input: number;
  output: number;
  cacheRead: number;
  /** The gateway's settled cost in USD (credits charged); 0 when it reported none. */
  costUsd: number;
  turns: number;
}

/** `needs_input`: it stopped to ask the user something (its answer ends with `NEEDS INPUT:`). */
export type SubagentStatus = "pending" | "running" | "done" | "needs_input" | "error" | "aborted" | "limit";

/** A subagent's progress or outcome. */
export interface SubagentProgress {
  status: SubagentStatus;
  /** The final answer, or the text so far while running. */
  output: string;
  /** The tools it called, in order (names only). */
  toolCalls: string[];
  usage: SubagentUsage;
  error?: string;
  /** The question it asked its lead with `ask_lead`, which ended its run. */
  question?: LeadQuestion;
  /** With `needs_input`: the question for the user (its answer ended with `NEEDS INPUT:`), and the answer it would use by default. */
  userQuestion?: string;
  defaultAnswer?: string;
}

export function emptyUsage(): SubagentUsage {
  return { input: 0, output: 0, cacheRead: 0, costUsd: 0, turns: 0 };
}

function lastAssistantText(messages: readonly unknown[]): string {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index] as { role?: string; content?: unknown };
    if (message.role !== "assistant" || !Array.isArray(message.content)) continue;
    const text = message.content
      .filter((part): part is { type: "text"; text: string } => (part as { type?: string }).type === "text")
      .map((part) => part.text)
      .join("")
      .trim();
    if (text !== "") return text;
  }
  return "";
}

/**
 * Run one subagent to its end. Never throws for the agent's own failures: an error, an abort or
 * the turn limit is the result's status. `onProgress` is called as it streams.
 */
export async function runSubagent(
  host: SubagentHost,
  spec: SubagentSpec,
  signal: AbortSignal | undefined,
  onProgress?: (progress: SubagentProgress) => void
): Promise<SubagentProgress> {
  const progress: SubagentProgress = { status: "running", output: "", toolCalls: [], usage: emptyUsage() };
  const report = () => onProgress?.({ ...progress, toolCalls: [...progress.toolCalls], usage: { ...progress.usage } });
  if (signal?.aborted) return { ...progress, status: "aborted", error: "Stopped before it started." };
  report();

  let session: Awaited<ReturnType<typeof createAgentSession>>["session"] | undefined;
  let stopped: "aborted" | "limit" | undefined;
  const onAbort = () => {
    stopped ??= "aborted";
    void session?.abort();
  };
  signal?.addEventListener("abort", onAbort, { once: true });
  try {
    const settingsManager = SettingsManager.inMemory({ compaction: { enabled: true } }, { projectTrusted: spec.projectTrusted });
    const resourceLoader = new DefaultResourceLoader({
      cwd: host.cwd,
      agentDir: host.agentDir,
      settingsManager,
      noExtensions: true,
      noSkills: true,
      noPromptTemplates: true,
      noThemes: true,
      appendSystemPrompt: [SUBAGENT_PROMPT, ...(spec.leadQuestions ? [ASK_LEAD_PROMPT] : []), ...(spec.instructions ? [`## Your role\n\n${spec.instructions}`] : [])],
      extensionFactories: [
        {
          name: "exp-code",
          factory: createExpCodeExtension({
            gateway: host.gateway,
            shell: host.shell,
            mediaFiles: host.mediaFiles,
            mediaCwd: host.mediaCwd,
            platformTools: host.platformTools,
            searchModel: spec.model.id,
            provider: { fetch: host.fetch, wire: host.wire, models: [spec.model] }
          })
        },
        ...(host.childExtensions ?? []).map((factory, index) => ({ name: `exp-code-subagent-host-${index}`, factory })),
        ...(spec.leadQuestions ? [{ name: "exp-code-ask-lead", factory: askLeadExtension }] : []),
        { name: "exp-code-identity", factory: createIdentityExtension() }
      ]
    });
    await resourceLoader.reload();
    const modelRuntime = await ModelRuntime.create({ credentials: new InMemoryCredentialStore(), modelsPath: null, refreshOnCreate: false });
    modelRuntime.registerProvider(GATEWAY_PROVIDER_ID, gatewayProviderConfig(host.gateway, gatewayProviderModels([spec.model], host.gateway, host.wire)));
    const model = modelRuntime.getModel(GATEWAY_PROVIDER_ID, spec.model.id);
    if (model === undefined) throw new Error(`model ${spec.model.id} is not registered`);
    ({ session } = await createAgentSession({
      cwd: host.cwd,
      agentDir: host.agentDir,
      modelRuntime,
      model,
      sessionManager: SessionManager.inMemory(host.cwd),
      settingsManager,
      resourceLoader,
      ...(spec.thinkingLevel === undefined ? {} : { thinkingLevel: spec.thinkingLevel }),
      tools: [...spec.tools.filter((name) => !SUBAGENT_EXCLUDED_TOOLS.includes(name) && name !== ASK_LEAD_TOOL), ...(spec.leadQuestions ? [ASK_LEAD_TOOL] : [])],
      excludeTools: [...SUBAGENT_EXCLUDED_TOOLS]
    }));
    const running = session;
    // Stopped while the session was being built.
    if (stopped !== undefined) return { ...progress, status: stopped, error: "Stopped before it started." };
    let current = "";
    running.subscribe((event: AgentSessionEvent) => {
      switch (event.type) {
        case "message_update":
          if (event.assistantMessageEvent.type === "text_delta") {
            current += event.assistantMessageEvent.delta;
            progress.output = current;
            report();
          }
          break;
        case "tool_execution_start":
          progress.toolCalls.push(event.toolName);
          report();
          break;
        case "tool_execution_end": {
          const details = (event.result as { details?: Partial<LeadQuestion> } | undefined)?.details;
          if (event.toolName === ASK_LEAD_TOOL && !event.isError && typeof details?.question === "string") {
            progress.question = { question: details.question, options: Array.isArray(details.options) ? details.options : [] };
            report();
          }
          break;
        }
        case "message_end": {
          if (event.message.role !== "assistant") break;
          const assistant = event.message as AssistantMessage;
          current = "";
          progress.usage.turns += 1;
          progress.usage.input += assistant.usage.input;
          progress.usage.output += assistant.usage.output;
          progress.usage.cacheRead += assistant.usage.cacheRead;
          if (assistant.usage.cost.totalFromProvider) progress.usage.costUsd += assistant.usage.cost.total;
          if (assistant.stopReason === "error") progress.error = assistant.errorMessage ?? "The model call failed.";
          else progress.error = undefined;
          if (progress.usage.turns >= host.maxTurns && assistant.stopReason === "toolUse") {
            stopped ??= "limit";
            void running.abort();
          }
          report();
          break;
        }
        default:
          break;
      }
    });
    await running.prompt(spec.task);
    const answer = lastAssistantText(running.messages);
    if (stopped === "limit") return { ...progress, status: "limit", output: answer, error: `Stopped after ${host.maxTurns} model calls.` };
    if (stopped === "aborted") return { ...progress, status: "aborted", output: answer, error: "Stopped." };
    if (progress.error !== undefined) return { ...progress, status: "error", output: answer };
    const asked = parseNeedsInput(answer);
    if (asked !== undefined) return { ...progress, status: "needs_input", output: answer, userQuestion: asked.question, ...(asked.defaultAnswer === undefined ? {} : { defaultAnswer: asked.defaultAnswer }) };
    return { ...progress, status: "done", output: answer };
  } catch (error) {
    if (stopped !== undefined) return { ...progress, status: stopped, error: stopped === "limit" ? `Stopped after ${host.maxTurns} model calls.` : "Stopped." };
    return { ...progress, status: "error", error: error instanceof Error ? error.message : String(error) };
  } finally {
    signal?.removeEventListener("abort", onAbort);
    session?.dispose();
  }
}
