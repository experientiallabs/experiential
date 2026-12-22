import { expect, it } from "vitest";
import { redactText, secretSpans } from "./redact.js";
import { redactSecrets as forVoice } from "./crew-media.js";
import { redactSecrets as forMemory } from "./main/crew-features/knowledge-io.js";
import { redact as forConnectors } from "./main/connector-session.js";
import { redact as forVault } from "./main/crew-features/shell/vault.js";

const key = `sk-ant-${"A".repeat(24)}`;

it("masks a URL's userinfo and an assigned value whole, in every caller", () => {
  const url = `see https://user:pre-${key}@example.com/path`;
  const assigned = `token=abc-${key} and more`;
  for (const redact of [forVoice, forMemory, (text: string) => forConnectors(text), (text: string) => forVault(text, [])]) {
    const shownUrl = redact(url);
    expect(shownUrl).not.toContain("user:");
    expect(shownUrl).not.toContain("pre-");
    expect(shownUrl).not.toContain(key);
    expect(shownUrl).toContain("@example.com/path");
    const shownAssigned = redact(assigned);
    expect(shownAssigned).toMatch(/^token=.+ and more$/);
    expect(shownAssigned).not.toContain("abc-");
    expect(shownAssigned).not.toContain(key);
  }
});

it("merges overlapping spans and masks each once, keeping a scheme word and a known value's label", () => {
  expect(secretSpans(`x ${key} y`)).toHaveLength(1);
  expect(redactText(`Authorization: Bearer abcdefghijklmnop`)).toBe("Authorization: Bearer [redacted]");
  expect(redactText("api_key = 'a b c' next")).toBe("api_key = [redacted] next");
  expect(redactText("value tok-1234 here", { values: [{ value: "tok-1234", label: "TOKEN" }] })).toBe("value [TOKEN] here");
  expect(redactText(`one ${key}, two`, { mask: "#" })).toBe("one #, two");
  expect(redactText("nothing secret here")).toBe("nothing secret here");
});
