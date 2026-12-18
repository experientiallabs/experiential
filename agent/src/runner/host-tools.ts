import { randomUUID } from "node:crypto";
import type { ToolDefinition } from "@earendil-works/pi-coding-agent";
import type { TSchema } from "typebox";

export interface HostTool {
  name: string; description: string; schema: Record<string, unknown>; readOnly: boolean;
  /** How long one call may take before the runner stops waiting (default five minutes). */
  timeoutMs?: number;
}
/** A call's result: text, or text with images (a model without vision gets a note in their place). */
type HostResult = string | { text: string; images?: { data: string; mimeType: string }[] };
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
      const result = await requestHost({ kind: "tools-call", id: randomUUID(), name, args: args as Record<string, unknown> }, signal, wait) as HostResult;
      if (result && typeof result === "object") {
        const images = (result.images ?? []).map(({ data, mimeType }) => ({ type: "image" as const, data, mimeType }));
        return { content: [{ type: "text" as const, text: String(result.text) }, ...images], details: {} };
      }
      return { content: [{ type: "text" as const, text: String(result) }], details: {} };
    },
  }));
}
