import { describe, expect, it } from "vitest";
import { MAX_HELD_STREAM_CHARS, scrubSecrets, streamSafeLength } from "./secret-scrub.js";

describe("streamSafeLength", () => {
  it("holds back only what could still become a credential", () => {
    expect(streamSafeLength("key sk-abc")).toBe(4);
    expect(streamSafeLength("done. ")).toBe(6);
    expect(streamSafeLength("auth Bearer ")).toBe(5);
    expect(streamSafeLength("x\n-----BEGIN RSA PRIV")).toBe(2);
    expect(streamSafeLength("x\n-----BEGIN RSA PRIVATE KEY-----\nabc\n")).toBe(2);
    expect(streamSafeLength("x -----BEGIN CERTIFICATE-----\n")).toBe(30);
    const done = "x -----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----\n";
    expect(streamSafeLength(done)).toBe(done.length);
  });

  it("never holds more than the bound", () => {
    const text = `a ${"b".repeat(MAX_HELD_STREAM_CHARS + 10)}`;
    expect(streamSafeLength(text)).toBe(text.length - MAX_HELD_STREAM_CHARS);
  });

  it("splits so the written part and the rest scrub to the whole text scrubbed", () => {
    const text = `token ghp_${"a".repeat(36)} then sk-${"b".repeat(10)}`;
    const cut = streamSafeLength(text);
    expect(scrubSecrets(text.slice(0, cut)).text).toBe("token [secret removed] then ");
  });

  it("stays linear on a long delta of token characters that ends in a space", () => {
    const text = `${"a".repeat(2_000_000)} `;
    const started = performance.now();
    expect(streamSafeLength(text)).toBe(text.length);
    expect(performance.now() - started).toBeLessThan(500);
  });
});
