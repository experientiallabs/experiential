import { describe, expect, it } from "vitest";
import { reviewPr } from "./pr.js";
import { normalizeReports } from "./sarif.js";

const baseSha = "a".repeat(40), headSha = "b".repeat(40);
const repositoryUri = "https://example.org/repo";
const path = "lib/my file.ts";
const changes = [{ path, start: 7, end: 8 }];
const rule = { id: "config-label", properties: { precision: "very-high" } };
const driver = { name: "policy", version: "1.0", rules: [rule] };
const invocation = { executionSuccessful: true, exitCode: 0 };
const location = (uri = "lib/my%20file.ts", startLine = 7) => ({
  physicalLocation: { artifactLocation: { uri }, region: { startLine } },
});
const result = {
  ruleId: rule.id, ruleIndex: 0, message: { text: "private message" }, level: "note",
  partialFingerprints: { primaryLocationLineHash: "39fa2ee980eb94b0:1" }, locations: [location()],
};
function document(revisionId: string, overrides = {}) {
  return { version: "2.1.0", runs: [{
    tool: { driver }, invocations: [invocation], versionControlProvenance: [{ repositoryUri, revisionId }],
    results: revisionId === headSha ? [result] : [], ...overrides,
  }] };
}
const check = { name: "lint", base: document(baseSha), head: document(headSha) };
const input = { format: "sarif-2.1.0", complete: true, baseSha, headSha, changes, checks: [check] };
const review = (data: unknown) => reviewPr(normalizeReports(data));
function incomplete(data: unknown) {
  const report = review(data);
  expect(report).toMatchObject({ status: "incomplete", count: null });
  expect(report.summary).not.toMatch(/private|lib\/|example.org/);
}

describe("normalizeReports", () => {
  it("never gives a SARIF content hash verified occurrence identity", () => {
    // Identical line text can occur more than once. Only a native producer can attest identity.
    expect(normalizeReports({ ...input, fingerprintKind: "occurrence" })).toBeNull();
    expect(normalizeReports({ ...input, checks: [{ ...check, fingerprintKind: "occurrence" }] })).toBeNull();
    const annotated = { ...result, properties: { fingerprintKind: "occurrence" } };
    const head = document(headSha, { results: [annotated] });
    expect(normalizeReports({ ...input, checks: [{ ...check, head }] })).toEqual(normalizeReports(input));
  });

  it("forwards native comparisons unchanged for validation by reviewPr", () => {
    const empty = { complete: true, findings: [] };
    for (const fingerprintKind of ["occurrence", "content", "invalid"]) {
      const comparison = { complete: true, changes, checks: [{ name: "lint", base: empty, head: empty, fingerprintKind }] };
      expect(normalizeReports(comparison)).toBe(comparison);
    }
  });

  it("projects only comparison fields and uses precision rather than severity", () => {
    const normalized = normalizeReports(input);
    expect(normalized).toEqual({ complete: true, baseSha, headSha, changes, checks: [{
      name: "lint", base: { complete: true, findings: [] }, head: { complete: true, findings: [{
        rule: rule.id, path, line: 7, confidence: "high", fingerprint: "39fa2ee980eb94b0:1",
      }] },
    }] });
    expect(normalizeReports(normalized)).toBe(normalized);
    expect(review(input)).toEqual({ status: "review", count: 1,
      summary: "1 new high-confidence finding on checked lines:\n- `lint / config-label` at `lib/my file.ts:7`"
        + "\n\nReview the original reports before merging." });
    for (const precision of ["high", "medium", "low"]) {
      const tool = { driver: { ...driver, rules: [{ ...rule, properties: { precision } }] } };
      const head = document(headSha, { tool, results: [{ ...result, level: "error" }] });
      expect(review({ ...input, checks: [{ ...check, head }] }).count).toBe(precision === "high" ? 1 : 0);
    }
  });

  it("keeps a shifted content match uncertain on added lines, even with a verified file rename", () => {
    for (const old of ["lib/my%20file.ts", "old.ts"]) {
      const base = document(baseSha, { results: [{ ...result, locations: [location(old, 3)] }] });
      const renames = old === "old.ts" ? [{ base: old, head: path }] : [];
      const comparison = { ...input, renames, checks: [{ ...check, base }] };
      const report = review(comparison);
      expect(report).toMatchObject({ status: "incomplete", count: null, uncertain: 1 });
      expect(report.summary).not.toMatch(/private|lib\/|old.ts|39fa2ee/);
      // A shift outside the added lines leaves no candidate, so there is no uncertainty to report.
      expect(review({ ...comparison, changes: [{ path, start: 8, end: 8 }] })).toEqual({
        status: "clear", count: 0, summary: "No confirmed new high-confidence findings on checked lines.",
      });
    }
  });

  it("retains a confirmed increase separately from a possible replacement without exposing hashes", () => {
    const base = document(baseSha, { results: [result] });
    const copy = { ...result, locations: [location(undefined, 8)], properties: { fingerprintKind: "occurrence" } };
    const head = document(headSha, { results: [result, copy] });
    const report = review({ ...input, checks: [{ ...check, base, head }] });
    expect(report).toMatchObject({ status: "review", count: 1, uncertain: 1 });
    expect(report.summary).toContain("exact line ambiguous");
    expect(report.summary).not.toMatch(/private|39fa2ee|file.ts:[78]/);
  });

  it("cannot bypass native conflict and completeness checks", () => {
    const finding = { rule: rule.id, path, line: 7, confidence: "high", fingerprint: "id" };
    const base = { complete: true, findings: [finding] };
    const native = { name: "lint", fingerprintKind: "occurrence", base, head: base };
    const envelope = { complete: true, changes, checks: [native] };
    expect(review(envelope).status).toBe("clear");
    incomplete({ ...envelope, checks: [{ ...native, base: { ...base, complete: false } }] });
    incomplete({ ...envelope, checks: [{ ...native, head: { ...base, findings: [finding, { ...finding, line: 8 }] } }] });
    incomplete({ ...input, checks: [{ ...check, fingerprintKind: "occurrence" }] });
  });

  it("does not turn a missing, failed or ambiguous baseline into a clear result on an empty head", () => {
    const head = document(headSha, { results: [] });
    const failed = [
      undefined, null, { ...check.base, version: "2.0.0" }, { ...check.base, runs: [] },
      { ...check.base, runs: [...check.base.runs, ...check.base.runs] },
      ...[{ results: undefined }, { results: null }, { invocations: [] }, { invocations: [invocation, invocation] },
        { externalPropertyFileReferences: {} }, { conversion: {} }, { tool: { driver, extensions: [] } },
        ...[{}, { executionSuccessful: false }, { ...invocation, exitCode: 1 }, { ...invocation, exitSignalName: "SIGTERM" },
          { ...invocation, toolConfigurationNotifications: [{ level: "error" }] },
          { ...invocation, toolExecutionNotifications: [{ exception: {} }] }].map(value => ({ invocations: [value] })),
      ].map(overrides => document(baseSha, overrides)),
    ];
    for (const base of failed) incomplete({ ...input, checks: [{ ...check, base, head }] });
  });

  it("requires revision, repository and driver identity for every pair", () => {
    for (const patch of [{ format: "other" }, { complete: false }, { baseSha: undefined }, { headSha: baseSha },
      { checks: [] }, { checks: [check, check] }, { checks: [{ ...check, head: undefined }] }]) incomplete({ ...input, ...patch });
    const provenance = { repositoryUri, revisionId: headSha };
    for (const versionControlProvenance of [[], [provenance, provenance], [{ repositoryUri }], [{ revisionId: headSha }],
      [{ ...provenance, revisionId: baseSha }], [{ ...provenance, repositoryUri: "https://example.org/other" }]]) {
      incomplete({ ...input, checks: [{ ...check, head: document(headSha, { versionControlProvenance }) }] });
    }
    const other = (revisionId: string) => document(revisionId, {
      versionControlProvenance: [{ revisionId, repositoryUri: "https://example.org/other" }],
    });
    incomplete({ ...input, checks: [check, { name: "other", base: other(baseSha), head: other(headSha) }] });
    for (const patch of [{ name: "other" }, { version: "2.0" }, { version: undefined }, { rules: [rule, rule] },
      { rules: [] }, { rules: [{ id: rule.id }] }, { rules: [{ ...rule, properties: { precision: "critical" } }] }]) {
      const head = document(headSha, { tool: { driver: { ...driver, ...patch } } });
      incomplete({ ...input, checks: [{ ...check, head }] });
    }
  });

  it("binds every supervised run to the exact trusted HTTPS repository URI", () => {
    const trusted = { repositoryUri };
    expect(normalizeReports(input, trusted)).toEqual(normalizeReports(input));
    for (const uri of ["https://example.org/other", `${repositoryUri}/`, "https://EXAMPLE.org/repo"]) {
      const other = (revisionId: string) => document(revisionId, { versionControlProvenance: [{ revisionId, repositoryUri: uri }] });
      const wrong = { ...input, checks: [{ ...check, base: other(baseSha), head: other(headSha) }] };
      expect(review(wrong).status).toBe("review"); // Standalone checks consistency only.
      expect(normalizeReports(wrong, trusted)).toBeNull();
    }
    for (const uri of ["", "repo", "not a URL", "file:///repo", "http://example.org/repo", "https://example.org",
      "https://user:private@example.org/repo", `${repositoryUri}?private`, `${repositoryUri}#private`, ` ${repositoryUri}`]) {
      const malformed = (revisionId: string) => document(revisionId, { versionControlProvenance: [{ revisionId, repositoryUri: uri }] });
      const invalid = { ...input, checks: [{ ...check, base: malformed(baseSha), head: malformed(headSha) }] };
      expect(normalizeReports(invalid, { repositoryUri: uri })).toBeNull();
    }
  });

  it("invalidates the entire comparison for an unsupported result, even outside the diff", () => {
    const invalid = [
      { ruleId: "other" }, { ruleIndex: 1 }, { rule: {} }, { message: undefined }, { suppressions: [{}] },
      { kind: "pass" }, { baselineState: "absent" }, { partialFingerprints: {} },
      { locations: [] }, { locations: [location(), location()] }, { locations: [location("other.ts", 0)] },
      ...[{ uriBaseId: "SRC" }, { index: 0 }].map(extra => ({ locations: [{ physicalLocation: {
        artifactLocation: { uri: "private.ts", ...extra }, region: { startLine: 4 },
      } }] })),
      ...["/private", "file:///private", "private%", "private?query", "private#frag", "%2e%2e/private", "a%2Fprivate",
        "a%5Cprivate", "private%00"].map(uri => ({ locations: [location(uri)] })),
    ];
    for (const patch of invalid) {
      const head = document(headSha, { results: [result, { ...result, ...patch }] });
      incomplete({ ...input, changes: [], checks: [{ ...check, head }] });
    }
  });
});
