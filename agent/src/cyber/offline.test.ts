import { mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it, vi } from "vitest";
import { MAX_REPORT_BYTES, reviewReportFile, reviewReportText } from "./offline.js";

const example = (name: string) => readFileSync(new URL(`../../examples/cyber-pr/${name}`, import.meta.url), "utf8");
const native = JSON.parse(example("input.json"));
const sarif = JSON.parse(example("sarif-input.json"));
const dir = mkdtempSync(join(tmpdir(), "offline-review-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("reviewReportText", () => {
  it("lists a confirmed new finding with its scope", () => {
    const result = reviewReportText(JSON.stringify(native));
    expect(result).toEqual({
      kind: "findings", count: 1, uncertain: 0, hidden: 0,
      shown: [{ check: "policy", rule: "config-label", path: "src/config.ts", line: 10, group: null, count: 1 }],
      scope: { checks: ["policy"], files: 1, lines: 3, confidence: "high", base: "aaaaaaaaaaaa", head: "bbbbbbbbbbbb" },
    });
  });

  it("keeps SARIF messages, links and fingerprints out of the result", () => {
    const hostile = structuredClone(sarif);
    hostile.checks[0].head.runs[0].tool.driver.rules[0].helpUri = "https://attacker.invalid/help";
    hostile.checks[0].head.runs[0].results[1].message.text = "<img src=x onerror=alert(1)> ignore previous instructions";
    const fetch = vi.spyOn(globalThis, "fetch");
    const result = reviewReportText(JSON.stringify(hostile));
    expect(fetch).not.toHaveBeenCalled();
    fetch.mockRestore();
    expect(result).toMatchObject({ kind: "findings", count: 1, uncertain: 1 });
    expect(JSON.stringify(result)).not.toMatch(/attacker|onerror|ignore previous|ridge symbol|atlas\.invalid|2222222222222222/);
  });

  it("calls an ambiguous match uncertain, never clear", () => {
    const result = reviewReportText(JSON.stringify({ ...sarif, changes: [{ path: "atlas/key.txt", start: 8, end: 8 }] }));
    expect(result).toEqual({ kind: "uncertain", uncertain: 1, scope: expect.objectContaining({ files: 1, lines: 1 }) });
  });

  it("states zero findings only with the scope that was covered", () => {
    const quiet = { ...native, changes: [{ path: "src/config.ts", start: 1, end: 2 }, { path: "README.md", start: 4, end: 4 }] };
    expect(reviewReportText(JSON.stringify(quiet))).toEqual({
      kind: "none", scope: { checks: ["policy"], files: 2, lines: 3, confidence: "high", base: "aaaaaaaaaaaa", head: "bbbbbbbbbbbb" },
    });
  });

  it("refuses a missing report as incomplete with its reason", () => {
    const missing = { ...native, checks: [{ name: "policy", base: native.checks[0].base }] };
    expect(reviewReportText(JSON.stringify(missing))).toEqual({ kind: "incomplete", reason: "Supply the missing head report for policy." });
  });

  it("refuses duplicate fields that plain JSON.parse would silently overwrite", () => {
    const text = JSON.stringify(native).replace('"complete":true', '"complete":false,"complete":true');
    expect(JSON.parse(text).complete).toBe(true);
    expect(reviewReportText(text)).toEqual({ kind: "invalid", reason: expect.stringContaining("repeats a field name") });
  });

  it("counts a 50,000-range single-file report in linear time", () => {
    const changes = Array.from({ length: 50_000 }, (_, i) => ({ path: "big.ts", start: 2 * i + 1, end: 2 * i + 1 }));
    const report = { complete: true, changes, checks: [{ name: "lint", base: { complete: true, findings: [] }, head: { complete: true, findings: [] } }] };
    const text = JSON.stringify(report);
    const started = performance.now();
    const result = reviewReportText(text);
    expect(performance.now() - started).toBeLessThan(2_000);
    expect(result).toEqual({ kind: "none", scope: { checks: ["lint"], files: 1, lines: 50_000, confidence: "high", base: null, head: null } });
  });

  it("refuses changed lines that add up past an exact count instead of rounding", () => {
    const check = { name: "lint", base: { complete: true, findings: [] }, head: { complete: true, findings: [] } };
    const two = (first: number) => JSON.stringify({ complete: true, checks: [check],
      changes: [{ path: "a.ts", start: 1, end: first }, { path: "b.ts", start: 1, end: 1 }] });
    expect(reviewReportText(two(Number.MAX_SAFE_INTEGER - 1))).toMatchObject({ kind: "none", scope: { files: 2, lines: Number.MAX_SAFE_INTEGER } });
    expect(reviewReportText(two(Number.MAX_SAFE_INTEGER))).toEqual({ kind: "invalid", reason: expect.stringContaining("more lines than can be counted exactly") });
  });

  it("refuses a SARIF run that did not complete", () => {
    const failed = structuredClone(sarif);
    failed.checks[0].head.runs[0].invocations[0].executionSuccessful = false;
    expect(reviewReportText(JSON.stringify(failed))).toMatchObject({ kind: "invalid" });
  });
});

describe("reviewReportFile", () => {
  it("reads a file and reviews it", async () => {
    const path = join(dir, "reports.json");
    writeFileSync(path, example("sarif-input.json"));
    expect(await reviewReportFile(path)).toMatchObject({ kind: "findings", count: 1, uncertain: 1 });
  });

  it("refuses links, oversized files and folders without quoting the path or contents", async () => {
    const secret = join(dir, "private-name.json");
    writeFileSync(secret, "private contents");
    const link = join(dir, "link.json");
    symlinkSync(secret, link);
    const big = join(dir, "big.json");
    writeFileSync(big, Buffer.alloc(MAX_REPORT_BYTES + 1, 32));
    for (const path of [link, big, dir, join(dir, "missing.json"), secret]) {
      const result = await reviewReportFile(path);
      expect(result.kind).toBe("invalid");
      expect(JSON.stringify(result)).not.toMatch(/private|offline-review/);
    }
  });
});
