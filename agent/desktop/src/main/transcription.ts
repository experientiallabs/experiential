import type { GatewayConfig } from "../../../src/gateway/config.js";
import { audioModels } from "../crew-media.js";


/** The gateway's speech-to-text model, read from its own model list. */
export async function transcriptionModel(gateway: GatewayConfig, fetcher: typeof fetch = fetch): Promise<string> {
  const response = await fetcher(`${gateway.baseUrl}/models`, { headers: { authorization: `Bearer ${gateway.apiKey}` }, signal: AbortSignal.timeout(15_000) });
  if (!response.ok) throw new Error(`The gateway's model list answered ${response.status}.`);
  const listed = ((await response.json()) as { data?: { id?: unknown }[] }).data ?? [];
  // The one audio classifier (Deepgram's Nova-3 first; a chat model named like Nova is never picked).
  const model = audioModels(listed.flatMap((entry) => typeof entry.id === "string" ? [entry.id] : [])).transcription[0];
  if (!model) throw new Error("This account has no speech-to-text model.");
  return model;
}

/** Turns recorded speech into text through the gateway's /audio/transcriptions. */
export async function transcribe(gateway: GatewayConfig, audio: Buffer, mimeType: string, fetcher: typeof fetch = fetch): Promise<string> {
  if (!audio.length) return "";
  const model = await transcriptionModel(gateway, fetcher);
  const form = new FormData();
  form.append("model", model);
  form.append("file", new Blob([new Uint8Array(audio)], { type: mimeType }), mimeType.includes("webm") ? "narration.webm" : "narration.wav");
  const response = await fetcher(`${gateway.baseUrl}/audio/transcriptions`, { method: "POST", headers: { authorization: `Bearer ${gateway.apiKey}` }, body: form, signal: AbortSignal.timeout(120_000) });
  if (!response.ok) throw new Error(`Transcription failed (${response.status}).`);
  const body = (await response.json()) as { text?: unknown };
  return typeof body.text === "string" ? body.text.trim() : "";
}
