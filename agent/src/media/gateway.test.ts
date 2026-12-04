import { describe, expect, it } from "vitest";
import { errorText, MediaGateway } from "./gateway.js";

describe("media gateway", () => {
  it("sends the run's key and trace headers and reports refusals without the key", async () => {
    const seen: Record<string, string>[] = [];
    const fetch = (async (_url: string, init: RequestInit) => {
      seen.push(init.headers as Record<string, string>);
      return Response.json({ error: { message: "bad key xpl_secret123" } }, { status: 402 });
    }) as unknown as typeof globalThis.fetch;
    const gateway = new MediaGateway({ kind: "hosted", baseUrl: "https://api.example/v1/", apiKey: "xpl_k", headers: { "x-trace": "t", "X-Explabs-Session-Id": "s", "X-Explabs-Tags": "{}" } }, { fetch });
    await expect(gateway.postJson("/images/generations", {})).rejects.toThrow("The gateway refused the request (402): bad key [redacted key]");
    expect(seen[0]).toMatchObject({ authorization: "Bearer xpl_k", "x-trace": "t", "X-Explabs-Session-Id": "s", "content-type": "application/json" });
    // The gateway refuses tags on its media routes.
    expect(seen[0]).not.toHaveProperty("X-Explabs-Tags");
  });

  it("reads the gateway's error text", () => {
    expect(errorText('{"error":"nope"}')).toBe("nope");
    expect(errorText("plain")).toBe("plain");
  });
});
