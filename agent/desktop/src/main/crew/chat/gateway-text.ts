import type { GatewayConfig } from "../../../../../src/gateway/config.js";

/**
 * One short text answer from the gateway, outside any run: a summary for compaction or a
 * suggested reply. Streams like every other call (the gateway's chat route is streaming).
 */
export async function gatewayText(gateway: Pick<GatewayConfig, "baseUrl" | "apiKey">, model: string, messages: { role: "system" | "user"; content: string }[], signal?: AbortSignal): Promise<string> {
  const response = await fetch(`${gateway.baseUrl.replace(/\/+$/, "")}/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json", authorization: `Bearer ${gateway.apiKey}` },
    body: JSON.stringify({ model, messages, stream: true, max_tokens: 2048 }),
    signal: signal ?? AbortSignal.timeout(120_000),
  });
  if (!response.ok || !response.body) throw new Error(`The model did not answer (${response.status}).`);
  let text = "";
  let buffer = "";
  const decoder = new TextDecoder();
  for await (const chunk of response.body as unknown as AsyncIterable<Uint8Array>) {
    buffer += decoder.decode(chunk, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      const data = line.startsWith("data:") ? line.slice(5).trim() : "";
      if (!data || data === "[DONE]") continue;
      try {
        const delta = (JSON.parse(data) as { choices?: { delta?: { content?: unknown } }[] }).choices?.[0]?.delta?.content;
        if (typeof delta === "string") text += delta;
      } catch { /* A keep-alive or a foreign line. */ }
    }
  }
  return text.trim();
}
