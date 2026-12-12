/**
 * The Experiential platform tools: read-only access to the organization behind the session's
 * hosted gateway key (its request log, usage, models, and evaluations).
 *
 * Safety defaults. The tools can read the organization's stored prompts and responses, so a
 * prompt injection in anything the agent reads (a web page, a file) could try to make it fetch
 * traces and copy them somewhere. The interactive CLI and desktop app enable these tools by
 * default. Set `EXP_CODE_PLATFORM_TOOLS=0` to turn them off.
 * The headless runner (hosted sandboxes) never enables them unless its host asks explicitly.
 */

import { tmpdir } from "node:os";
import type { ToolDefinition } from "@earendil-works/pi-coding-agent";
import { materializeSkills } from "../extension/skills.js";
import type { GatewayConfig } from "../gateway/config.js";
import { createModelsTool } from "./catalog.js";
import { PlatformClient, platformOrigin } from "./client.js";
import { createEvalsTool } from "./evals.js";
import { createGetRequestTool, createSearchRequestsTool } from "./requests.js";
import { TRACES_SKILL, TRACES_SKILL_NAME } from "./skill.js";
import { createUsageTool } from "./usage.js";

export { PLATFORM_TOOLS_ENV, platformToolsEnabled } from "./settings.js";

/** Tool names the platform tools register. */
export const PLATFORM_TOOL_NAMES = [
  "experiential_search_requests",
  "experiential_get_request",
  "experiential_usage",
  "experiential_models",
  "experiential_evals"
] as const;

export interface PlatformToolsOptions {
  fetch?: typeof globalThis.fetch;
  timeoutMs?: number;
}

/**
 * The platform tools for a gateway, or an empty list when it has no platform API (a local `exp`
 * gateway, or a base URL that does not end in `/v1`).
 */
export function createPlatformTools(gateway: GatewayConfig, options: PlatformToolsOptions = {}): ToolDefinition[] {
  const origin = platformOrigin(gateway);
  if (origin === undefined) return [];
  const client = new PlatformClient({ origin, apiKey: gateway.apiKey, fetch: options.fetch, timeoutMs: options.timeoutMs });
  return [createSearchRequestsTool(client), createGetRequestTool(client), createUsageTool(client), createModelsTool(client), createEvalsTool(client)] as unknown as ToolDefinition[];
}

/**
 * The directory holding the `experiential-traces` skill, written under `root` (it describes the
 * platform tools, so it is offered only where they are registered).
 */
export function tracesSkillDir(root: string = tmpdir()): string {
  return materializeSkills({ [TRACES_SKILL_NAME]: { "SKILL.md": TRACES_SKILL } }, root);
}

export { PlatformClient, PlatformError, platformOrigin } from "./client.js";
export { TRACES_SKILL, TRACES_SKILL_NAME } from "./skill.js";
