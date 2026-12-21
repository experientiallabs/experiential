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

  it("keeps every credential whole wherever a flush cuts it, a private key header's closing dashes included", () => {
    const secrets = [
      "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAsecretbody\nqrstuvwx\n-----END RSA PRIVATE KEY-----",
      `sk-${"A1b2".repeat(6)}`,
      `Bearer ${"q".repeat(30)}`,
      `xox${"b"}-${"7".repeat(12)}`,
    ];
    for (const secret of secrets) {
      const text = `see: ${secret} done`;
      for (let at = 1; at < text.length; at++) {
        const first = text.slice(0, at);
        const cut = streamSafeLength(first);
        const written = scrubSecrets(first.slice(0, cut)).text + scrubSecrets(first.slice(cut) + text.slice(at)).text;
        expect(written, `cut at ${at}`).toBe("see: [secret removed] done");
      }
    }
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

  it("never cuts inside a complete private key block, with or without a trailing newline", () => {
    const key = "-----BEGIN RSA PRIVATE KEY-----\nMIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu\n-----END RSA PRIVATE KEY-----";
    for (const text of [`here ${key}`, `here ${key} `, `here ${key}\nmore`]) {
      const cut = streamSafeLength(text);
      expect(scrubSecrets(text.slice(0, cut)).text + scrubSecrets(text.slice(cut)).text).toBe(scrubSecrets(text).text);
    }
  });
});
