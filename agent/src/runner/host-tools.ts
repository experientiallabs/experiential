import { randomUUID } from "node:crypto";
import type { ToolDefinition } from "@earendil-works/pi-coding-agent";
import type { TSchema } from "typebox";
import type { ToolMedia } from "./protocol.js";

export interface HostTool {
  name: string; description: string; schema: Record<string, unknown>; readOnly: boolean;
  /** How long one call may take before the runner stops waiting (default five minutes). */
  timeoutMs?: number;
}
/** A host tool's result when it carries pictures (a screenshot) beside its text. A plain string is text only. */
/** The picture types models accept from a tool. */
const IMAGE_TYPES = ["image/png", "image/jpeg", "image/gif", "image/webp"];
export interface HostToolResult {
  text: string; images?: { data: string; mimeType: string }[];
  /** The same pictures saved in the working folder by the host, for the chat to show (a connector's image). */
  media?: ToolMedia[];
}
const MAX_HOST_IMAGES = 4;
const MAX_HOST_IMAGE_BASE64 = 12 * 1024 * 1024;

/** The model-facing content of a host tool's result: its text, then any valid images. */
export function hostToolContent(result: unknown): ({ type: "text"; text: string } | { type: "image"; data: string; mimeType: string })[] {
  if (!result || typeof result !== "object" || Array.isArray(result) || typeof (result as HostToolResult).text !== "string") return [{ type: "text", text: String(result) }];
  const { text, images } = result as HostToolResult;
  const valid = (Array.isArray(images) ? images : []).filter((image) => image && typeof image.data === "string" && image.data.length > 0
    && image.data.length <= MAX_HOST_IMAGE_BASE64 && IMAGE_TYPES.includes(image.mimeType)).slice(0, MAX_HOST_IMAGES);
  return [{ type: "text", text }, ...valid.map((image) => ({ type: "image" as const, data: image.data, mimeType: image.mimeType }))];
}
/** The tool's details: the pictures the host saved, which the runner's tool_end event carries to the chat. */
export function hostToolDetails(result: unknown): { media?: ToolMedia[] } {
  const media = result && typeof result === "object" && !Array.isArray(result) ? (result as HostToolResult).media : undefined;
  return Array.isArray(media) && media.length ? { media: media.slice(0, MAX_HOST_IMAGES) } : {};
}
export type HostRequest =
  | { kind: "tools-list"; id: string }
  | { kind: "tools-call"; id: string; name: string; args: Record<string, unknown> }
  | { kind: "local-tool-review"; id: string; name: string; args: Record<string, unknown> }
  | { kind: "tools-cancel"; id: string };

/** The desktop host supplies only descriptors and results over its private parent IPC pipe. */
function requestHost(payload: HostRequest, signal?: AbortSignal, timeoutMs = 5 * 60_000): Promise<unknown> {
  return new Promise((resolve, reject) => {
    if (!process.connected || !process.send) { reject(new Error("The connection to exp-code closed.")); return; }
    const stop = AbortSignal.any([AbortSignal.timeout(payload.kind === "tools-list" ? 20_000 : timeoutMs), ...(signal ? [signal] : [])]);
    const cleanup = () => {
      process.off("message", receive);
      process.off("disconnect", disconnected);
      stop.removeEventListener("abort", abort);
    };
    const disconnected = () => { cleanup(); reject(new Error("The connection to exp-code closed.")); };
    const abort = () => {
      cleanup();
      if (process.connected) process.send?.({ kind: "tools-cancel", id: payload.id }, () => {});
      reject(new Error("The tool request was cancelled."));
    };
    function receive(message: unknown) {
      const reply = message as { kind?: string; id?: string; error?: string; result?: unknown } | null;
      if (reply?.kind !== "tools-result" || reply.id !== payload.id) return;
      cleanup();
      if (reply.error) reject(new Error(reply.error));
      else resolve(reply.result);
    }
    if (stop.aborted) { abort(); return; }
    process.on("message", receive);
    process.once("disconnect", disconnected);
    stop.addEventListener("abort", abort, { once: true });
    process.send(payload, error => { if (error) disconnected(); });
  });
}

export async function confirmLocalTool(name: string, args: Record<string, unknown>, signal?: AbortSignal): Promise<void> {
  const approved = await requestHost({ kind: "local-tool-review", id: randomUUID(), name, args }, signal);
  if (approved !== true) throw new Error("The user declined this tool request.");
}

export async function loadHostTools(): Promise<ToolDefinition[]> {
  const descriptors = await requestHost({ kind: "tools-list", id: randomUUID() }) as HostTool[];
  return descriptors.map(({ name, description, schema, readOnly, timeoutMs }) => ({
    name, label: name.replaceAll("_", " "), description, parameters: schema as TSchema, annotations: { readOnlyHint: readOnly },
    execute: async (_callId, args, signal) => {
      if (!args || typeof args !== "object" || Array.isArray(args)) throw new Error("Invalid connector arguments.");
      // The host enforces the tool's own limit; the runner also allows time for the person's approval.
      const wait = typeof timeoutMs === "number" && timeoutMs > 0 ? timeoutMs + 5 * 60_000 : undefined;
      const result = await requestHost({ kind: "tools-call", id: randomUUID(), name, args: args as Record<string, unknown> }, signal, wait);
      // Text, then any valid pictures (a screenshot, a connector's image).
      return { content: hostToolContent(result), details: hostToolDetails(result) };
    },
  }));
}
