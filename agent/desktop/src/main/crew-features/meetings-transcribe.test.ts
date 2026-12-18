import { describe, expect, it } from "vitest";
import { chooseTranscriptionModel, clock, formatTranscript, parseTranscription, problemLine, transcribeAudio } from "./meetings-transcribe.js";

const gateway = { baseUrl: "http://gw.test/v1", apiKey: "xpl_secret_key_123456" };
const listing = (...ids: string[]) => ({ object: "list", data: ids.map((id) => ({ id })) });

type Call = { url: string; init?: RequestInit };
function fakeFetch(answers: ((call: Call) => Response)[]): { fetch: typeof fetch; calls: Call[] } {
  const calls: Call[] = [];
  return {
    calls,
    fetch: (async (url: string, init?: RequestInit) => {
      const call = { url: String(url), init };
      calls.push(call);
      const answer = answers.shift();
      if (!answer) throw new Error("unexpected call");
      return answer(call);
    }) as typeof fetch,
  };
}
const json = (body: unknown, status = 200) => () => new Response(JSON.stringify(body), { status });

describe("transcription model choice", () => {
  it("prefers the Deepgram family, then whisper-like models, and never invents one", () => {
    expect(chooseTranscriptionModel(listing("gpt-6", "whisper-1", "deepgram/nova-3"))).toBe("deepgram/nova-3");
    expect(chooseTranscriptionModel(listing("gpt-6", "gpt-4o-transcribe", "whisper-1"))).toBe("gpt-4o-transcribe");
    expect(chooseTranscriptionModel(listing("flux-stt"))).toBe("flux-stt");
    expect(chooseTranscriptionModel(listing("gpt-6"))).toBeNull();
    expect(chooseTranscriptionModel(null)).toBeNull();
  });
});

describe("parsing answers", () => {
  it("merges a speaker's consecutive utterances into one turn and names speakers", () => {
    const parsed = parseTranscription({ utterances: [
      { start: 0, end: 2, speaker: 0, transcript: "Hello all." },
      { start: 2.5, end: 4, speaker: 0, transcript: "Let's start." },
      { start: 65, end: 70, speaker: 1, transcript: "Sounds  good." },
    ] }, 1000);
    expect(parsed.lines).toEqual([
      { atMs: 1000, speaker: "Speaker 1", text: "Hello all. Let's start." },
      { atMs: 66000, speaker: "Speaker 2", text: "Sounds good." },
    ]);
    expect(parsed.durationMs).toBe(70000);
  });

  it("reads OpenAI-style segments and plain text", () => {
    expect(parseTranscription({ segments: [{ start: 1, text: " One." }, { start: 3, text: "Two." }], duration: 4 }).lines).toEqual([{ atMs: 1000, text: "One." }, { atMs: 3000, text: "Two." }]);
    expect(parseTranscription({ text: "Just text." })).toEqual({ lines: [{ atMs: 0, text: "Just text." }], durationMs: 0 });
  });

  it("formats one timestamped line per turn", () => {
    expect(formatTranscript([{ atMs: 65_000, speaker: "Speaker 2", text: "Hi." }, { atMs: 3_725_000, text: "Late." }])).toBe("[1:05] Speaker 2: Hi.\n[1:02:05] Late.");
    expect(clock(0)).toBe("0:00");
  });
});

describe("transcribeAudio", () => {
  const piece = (offsetMs = 0) => ({ bytes: new Uint8Array([1, 2, 3]), offsetMs, name: "a.webm", mimeType: "audio/webm" });

  it("lists models, posts multipart with the chosen model and verbose output, and offsets pieces", async () => {
    const { fetch, calls } = fakeFetch([
      json(listing("whisper-1", "deepgram-nova-3")),
      json({ utterances: [{ start: 0, end: 1, speaker: 0, transcript: "First." }] }),
      json({ utterances: [{ start: 1, end: 2, speaker: 1, transcript: "Second." }] }),
    ]);
    const result = await transcribeAudio(gateway, [piece(0), piece(300_000)], { fetch });
    expect(calls.map((call) => call.url)).toEqual(["http://gw.test/v1/models", "http://gw.test/v1/audio/transcriptions", "http://gw.test/v1/audio/transcriptions"]);
    const form = calls[1]!.init!.body as FormData;
    expect(form.get("model")).toBe("deepgram-nova-3");
    expect(form.get("response_format")).toBe("verbose_json");
    expect((calls[1]!.init!.headers as Record<string, string>).authorization).toBe(`Bearer ${gateway.apiKey}`);
    expect(result).toMatchObject({ model: "deepgram-nova-3", speakers: ["Speaker 1", "Speaker 2"], durationMs: 302_000 });
    expect(result.lines[1]).toEqual({ atMs: 301_000, speaker: "Speaker 2", text: "Second." });
  });

  it("falls back to plain JSON when the model refuses the verbose format", async () => {
    const { fetch, calls } = fakeFetch([json(listing("whisper-1")), json({ error: { message: "response_format not supported" } }, 400), json({ text: "Plain." })]);
    const result = await transcribeAudio(gateway, [piece()], { fetch });
    expect((calls[2]!.init!.body as FormData).get("response_format")).toBe("json");
    expect(result.lines).toEqual([{ atMs: 0, text: "Plain." }]);
  });

  it("fails with one clear line that never shows the key", async () => {
    const { fetch } = fakeFetch([json(listing("whisper-1")), json({ error: { message: `bad key ${gateway.apiKey}\nmore` } }, 401)]);
    const error = await transcribeAudio(gateway, [piece()], { fetch }).catch((failure: Error) => failure);
    expect((error as Error).message).toMatch(/^Transcription failed \(HTTP 401\): bad key \[redacted\] more$/);
    await expect(transcribeAudio(gateway, [piece()], { fetch: fakeFetch([json(listing("gpt-6"))]).fetch })).rejects.toThrow("No speech recognition model is available on your account.");
    await expect(transcribeAudio(null, [piece()])).rejects.toThrow("Sign in to transcribe meetings.");
    const unreachable = (async () => { throw new TypeError("fetch failed"); }) as typeof fetch;
    await expect(transcribeAudio(gateway, [piece()], { fetch: unreachable })).rejects.toThrow("Transcription failed: could not reach the gateway.");
    expect(problemLine(gateway, 500, "")).toBe("Transcription failed (HTTP 500).");
  });
});
