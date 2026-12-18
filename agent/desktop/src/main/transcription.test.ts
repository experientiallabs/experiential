import { expect, it, vi } from "vitest";
import { transcribe } from "./transcription.js";

const gateway = { kind: "hosted" as const, baseUrl: "https://gateway.example/v1", apiKey: "xpl_test_only" };

it("picks the gateway's speech-to-text model and posts the audio to it", async () => {
  const fetcher = vi.fn<typeof fetch>(async (url, init) => {
    if (String(url).endsWith("/models")) return Response.json({ data: [{ id: "experiential-large" }, { id: "deepgram/nova-3" }] });
    const form = init!.body as FormData;
    expect(form.get("model")).toBe("deepgram/nova-3");
    expect((form.get("file") as File).type).toBe("audio/webm");
    expect(new Headers(init!.headers).get("authorization")).toBe("Bearer xpl_test_only");
    return Response.json({ text: " Do this for every row. " });
  });
  expect(await transcribe(gateway, Buffer.from("opus"), "audio/webm", fetcher)).toBe("Do this for every row.");
  expect(fetcher.mock.calls[1]![0]).toBe("https://gateway.example/v1/audio/transcriptions");
});

it("says so when the account has no speech model, and skips empty audio", async () => {
  const fetcher = vi.fn<typeof fetch>(async () => Response.json({ data: [{ id: "experiential-large" }] }));
  await expect(transcribe(gateway, Buffer.from("x"), "audio/webm", fetcher)).rejects.toThrow(/no speech-to-text model/);
  expect(await transcribe(gateway, Buffer.alloc(0), "audio/webm", fetcher)).toBe("");
});
