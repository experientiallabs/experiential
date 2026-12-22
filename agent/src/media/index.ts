/**
 * The media tools: the agent calls the platform's image, speech, transcription and video models
 * through the hosted gateway with the session's own key (generate_image, edit_image, speak,
 * transcribe, generate_video).
 *
 * Unlike the platform data tools they read nothing of the organization; they spend the key's
 * credits like any model call, so they are on wherever the gateway is the hosted one.
 */

import type { ToolDefinition } from "@earendil-works/pi-coding-agent";
import type { GatewayConfig } from "../gateway/config.js";
import type { RunMediaDefaults } from "../runner/protocol.js";
import { MediaCatalog, mediaOrigin } from "./catalog.js";
import { localMediaFileOperations, type MediaFileOperations } from "./files.js";
import { MediaGateway } from "./gateway.js";
import { createEditImageTool, createGenerateImageTool, createSpeakTool, createTranscribeTool } from "./tools.js";
import { createGenerateVideoTool } from "./video.js";

/** Tool names the media tools register. */
export const MEDIA_TOOL_NAMES = ["generate_image", "edit_image", "speak", "transcribe", "generate_video"] as const;

export interface MediaToolsOptions {
  fetch?: typeof globalThis.fetch;
  /** File operations (the runner's act as the sandbox account); defaults to the current user's. */
  files?: MediaFileOperations;
  /** The working directory outputs are saved under; defaults to the session's. */
  cwd?: string;
  /** Default models and voice when the agent names none (a desktop bot's media settings). */
  defaults?: RunMediaDefaults;
}

/** The media tools for a gateway, or none for a gateway without the platform's media surfaces. */
export function createMediaTools(gateway: GatewayConfig, options: MediaToolsOptions = {}): ToolDefinition[] {
  if (mediaOrigin(gateway) === undefined) return [];
  const deps = {
    catalog: new MediaCatalog(gateway, { fetch: options.fetch }),
    gateway: new MediaGateway(gateway, { fetch: options.fetch }),
    files: options.files ?? localMediaFileOperations,
    cwd: options.cwd,
    fetch: options.fetch,
    defaults: options.defaults,
    made: { images: 0, clips: 0 }
  };
  const speak = options.defaults?.speak === false ? [] : [createSpeakTool(deps)];
  return [createGenerateImageTool(deps), createEditImageTool(deps), ...speak, createTranscribeTool(deps), createGenerateVideoTool(deps)] as unknown as ToolDefinition[];
}

export { MediaCatalog } from "./catalog.js";
export type { MediaFileOperations } from "./files.js";
