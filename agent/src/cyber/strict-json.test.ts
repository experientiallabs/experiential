import { describe, expect, it } from "vitest";
import { parseStrictJson } from "./strict-json.js";

function expectInvalid(text: string) {
  try {
    parseStrictJson(text);
  } catch (error) {
    expect(error).toBeInstanceOf(SyntaxError);
    expect(error).toHaveProperty("message", "Invalid JSON");
    expect(error).not.toHaveProperty("cause");
    return;
  }
  throw new Error("Expected invalid JSON to be rejected");
}

describe("parseStrictJson", () => {
  it("keeps native semantics for scalars, unusual keys and strings containing apparent syntax", () => {
    for (const text of [
      "null", "true", "false", "-0", "1.25e+3", "1e400", "9007199254740993",
      String.raw`"\"key\":1,\"key\":2"`,
      String.raw`{"__proto__":1,"constructor":2,"":3,"\u0000":4,"\ud800":5}`,
      String.raw`{"é":0,"e\u0301":1,"A":2,"a":3,"a\\":4,"a\"":5}`,
      String.raw`{"text":"}] [{ \"a\":\"b\", \"a\":null \\","nested":[null,{"id":2}]}`
    ]) {
      expect(parseStrictJson(text)).toStrictEqual(JSON.parse(text));
    }
  });

  it("scopes repeated names to each object, including siblings nested in arrays", () => {
    const text = `{"id":1,"evidence":[[{"id":2,"text":"id"}],[{"id":3,"text":"id"}]]}`;
    expect(parseStrictJson(text)).toStrictEqual(JSON.parse(text));
  });

  it("rejects duplicates even after nested containers and across equivalent escape spellings", () => {
    for (const text of [
      `{"verdict":"hold","verdict":"clear"}`,
      `{"evidence":[[{"id":"private","data":[{"id":1}],"id" \r\n\t: "other"}]]}`,
      String.raw`{"\u0069d":1,"id":2}`,
      String.raw`{"\uD834\uDD1E":1,"𝄞":2}`,
      String.raw`{"\uD800":1,"\ud800":2}`,
      String.raw`{"\/":1,"/":2}`,
      String.raw`{"a\"b":1,"a\u0022b":2}`,
      String.raw`{"a\\":1,"a\u005c":2}`,
      `{"":1,"":1}`,
      `{"__proto__":1,"__proto__":2}`
    ]) expectInvalid(text);
  });

  it("rejects malformed input without exposing input snippets or native causes", () => {
    for (const text of [
      "", " \n", "private evidence", "[1,]", "[}", "{}{}", "null false", "01", "NaN",
      `{"private":"missing end`, `{"private": "bad\nnewline"}`, `{"private"\v: 1}`,
      String.raw`{"\u0xyz":0}`, String.raw`{"x":"\q"}`, '"private\\'
    ]) expectInvalid(text);
  });

  it("bounds total container depth, not just objects or just arrays", () => {
    const nested = (pairs: number) => `{"a":[`.repeat(pairs) + "0" + "]}".repeat(pairs);
    expect(parseStrictJson(nested(64))).toStrictEqual(JSON.parse(nested(64)));
    expectInvalid(`[${nested(64)}]`);
    expectInvalid("[".repeat(100_000) + "]".repeat(100_000));
  });

  it("accepts a full 50,000-row PR list and rejects one extra item", () => {
    const row = `{"rule":"a","path":"b","fingerprint":"c","confidence":"high","line":1}`;
    const other = `{"path":"a","rule":"b","line":2,"confidence":"medium","fingerprint":"d"}`;
    const rows = `${row},${other},`.repeat(25_000).slice(0, -1);
    expect(parseStrictJson(`{"findings":[${rows}]}`)).toHaveProperty("findings.length", 50_000);
    expectInvalid(`{"findings":[${rows},${row}]}`);
  });

  it("limits each object to 1,024 members, independent of sibling width", () => {
    const members = Array.from({ length: 1_024 }, (_, i) => `"key,${i}":","`).join(",");
    expect(parseStrictJson(`[{${members}},{${members}}]`)).toHaveLength(2);
    expectInvalid(`[{${members},"extra":0}]`);
  });

  it("counts 16,384 members across distinct ordered, decoded key sequences", () => {
    const records = Array.from({ length: 8_192 }, (_, i) => `{"a":${i},"b${i}":0}`).join(",");
    const repeated = String.raw`{"\u0061":false,"b0":"new value"}`;
    expect(parseStrictJson(`[${records},${repeated}]`)).toHaveLength(8_193);
    expectInvalid(`[${records},{"new":1}]`);
    expectInvalid(`[${records},{"b0":0,"a":0}]`);
  });

  it("allows varied SARIF fields and a full list of rule descriptors", () => {
    const rules = Array.from({ length: 50_000 }, (_, i) => ({
      id: `rule${i}`, properties: { precision: i % 2 ? "high" : "medium" }
    }));
    const results = [0, 1].map(i => ({
      ruleId: `rule${i}`, ...(i ? { ruleIndex: i, kind: "fail" } : {}),
      message: i ? { text: "Example" } : { id: "example" },
      partialFingerprints: { primaryLocationLineHash: `hash${i}` },
      locations: [{ physicalLocation: { artifactLocation: { uri: "file.js" }, region: { startLine: i + 1 } } }]
    }));
    const run = {
      tool: { driver: { name: "check", version: "1", rules } },
      invocations: [{ executionSuccessful: true }],
      versionControlProvenance: [{ repositoryUri: "https://example.invalid", revisionId: "a".repeat(40) }],
      results
    };
    const text = JSON.stringify({ version: "2.1.0", runs: [run] });
    expect(parseStrictJson(text)).toHaveProperty("runs.0.results", results);
  });

  it("counts exactly one million values including containers but not member names", () => {
    // Root + 19 * 50,001 + last array + 49,977 numbers + object + empty array.
    const full = `[${"0,".repeat(49_999)}0],`;
    const prefix = `[${full.repeat(19)}[${"0,".repeat(49_977)}{"x":[ \r\n`;
    expect(parseStrictJson(`${prefix}]}]]`)).toHaveLength(20);
    expectInvalid(`${prefix}0]}]]`);
  });

  it("handles an 8 MiB input and catches a duplicate after the large value", () => {
    const prefix = `{"evidence":[{"text":"`;
    const suffix = `","id":1}]}`;
    const body = prefix + "x".repeat(8 * 1024 * 1024 - prefix.length - suffix.length);
    expect(parseStrictJson(body + suffix)).toStrictEqual(JSON.parse(body + suffix));
    expectInvalid(body + String.raw`","\u0074ext":1}]}`);
  });
});
