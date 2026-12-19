import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { reviewPr, reviewPrDetailed } from "./pr.js";

const path = "src/config.ts";
const rename = { base: "src/settings.ts", head: path };
const revisions = { baseSha: "a".repeat(40), headSha: "b".repeat(40) };
const finding = (line: number, fingerprint = "same", confidence = "high") => ({
  rule: "config-label", path, line, fingerprint, confidence,
});
const report = (...findings: ReturnType<typeof finding>[]) => ({ complete: true, findings });
const check = { name: "policy", base: report(), head: report(finding(10)) };
const input = { complete: true, changes: [{ path, start: 8, end: 10 }], checks: [check] };

describe("reviewPr", () => {
  it("reports only newly reported high-confidence findings on added lines", () => {
    const example = JSON.parse(readFileSync(new URL("../../examples/cyber-pr/input.json", import.meta.url), "utf8"));
    expect(reviewPr(example)).toEqual({
      status: "review", count: 1,
      summary: "1 new high-confidence finding on checked lines:\n- `policy / config-label` at `src/config.ts:10`\n\nReview the original reports before merging.",
    });
  });

  it("compares all baseline confidences and ignores unrelated lines, files and low-confidence findings", () => {
    const base = report(finding(1, "same", "medium"));
    const head = report(finding(8), finding(9, "b", "low"), finding(10, "c", "medium"), finding(11, "d"),
      finding(7, "e"), { ...finding(9, "f"), path: "other/config.ts" });
    const clear = reviewPr({ ...input, checks: [{ ...check, fingerprintKind: "occurrence", base, head }] });
    expect(clear).toEqual({ status: "clear", count: 0, summary: "No confirmed new high-confidence findings on checked lines." });
    expect(reviewPr({ ...input, changes: [] })).toEqual(clear);
  });

  it("deduplicates each location without collapsing another occurrence of the same fingerprint", () => {
    const base = report(finding(7), finding(7));
    // Line 11 is outside the changes. It cannot prove that line 8 is new.
    const head = report(finding(8), finding(8), finding(11));
    const result = reviewPr({ ...input, checks: [{ ...check, base, head }] });
    expect(result).toMatchObject({ status: "incomplete", count: null, uncertain: 1 });
    expect(reviewPr({ ...input, checks: [{ ...check, base, head: report(...head.findings, finding(10)) }] }))
      .toMatchObject({ status: "review", count: 1, uncertain: 1 });
    // Both lines were added. Reusing the baseline line number does not establish lineage.
    const tied = reviewPr({ ...input, checks: [{ ...check, base: report(finding(9)), head: report(finding(8), finding(9)) }] });
    expect(tied.count).toBe(1);
    expect(tied.summary).toContain("`src/config.ts` (1 new, exact line ambiguous)");
    expect(tied.summary).not.toMatch(/src\/config\.ts:\d/);
  });

  it("matches a moved file only by explicit rename and still reports a new copy on its head path", () => {
    const base = report({ ...finding(4, "same", "low"), path: rename.base });
    const moved = { ...check, fingerprintKind: "occurrence", base };
    const evidence = { ...input, checks: [moved] };
    expect(reviewPr({ ...input, checks: [{ ...check, base }] }).count).toBe(1);
    // An attested ID cannot cross paths without a verified rename.
    expect(reviewPr(evidence)).toMatchObject({ status: "incomplete", count: null });
    expect(reviewPr({ ...evidence, renames: [rename] }).status).toBe("clear");
    expect(reviewPr({ ...evidence, renames: [rename], changes: [] }).status).toBe("clear");
    const copy = reviewPr({ ...input, renames: [rename], checks: [{ ...moved, head: report(finding(9, "distinct"), finding(12)) }] });
    expect(copy.count).toBe(1);
    expect(copy.summary).toContain("src/config.ts:9");
    expect(copy.summary).not.toContain(rename.base);
  });

  it("rejects ambiguous or malformed renames even when no findings would be displayed", () => {
    const other = "private.ts";
    const invalid = [null, {}, [null], [rename, rename], [{ ...rename, head: rename.base }],
      [rename, { ...rename, base: other }], [rename, { ...rename, head: other }],
      [rename, { base: path, head: other }], [{ base: other, head: rename.base }, rename],
      [rename, { base: path, head: rename.base }], [{ ...rename, base: "../private" }],
      [{ ...rename, head: "/private" }], [{ ...rename, extra: true }], Array(50_001).fill(rename)];
    for (const renames of invalid) {
      const result = reviewPr({ ...input, changes: [], renames });
      expect(result).toMatchObject({ status: "incomplete", count: null });
      expect(result.summary).not.toMatch(/private|src\//);
    }
    const evidence = { ...input, renames: [rename] };
    const old = { ...finding(1), path: rename.base };
    expect(reviewPr({ ...evidence, changes: [{ path: rename.base, start: 1, end: 2 }] }).status).toBe("incomplete");
    expect(reviewPr({ ...evidence, checks: [{ ...check, base: report(finding(1)) }] }).status).toBe("incomplete");
    expect(reviewPr({ ...evidence, checks: [{ ...check, head: report(old) }] }).status).toBe("incomplete");
  });

  it("requires a complete, well-formed revision pair when supplied", () => {
    expect(reviewPr({ ...input, ...revisions, renames: [] })).toEqual(reviewPr(input));
    for (const pair of [{ baseSha: revisions.baseSha }, { headSha: revisions.headSha },
      { ...revisions, headSha: "short" }, { ...revisions, baseSha: "A".repeat(40) }, { ...revisions, baseSha: null }]) {
      expect(reviewPr({ ...input, ...pair }).status).toBe("incomplete");
    }
  });

  it("does not use a low-confidence copy to rule out a move of the high-confidence one", () => {
    const base = report(finding(3), finding(3, "same", "low"));
    const head = report(finding(8), finding(8, "same", "medium"), finding(9, "same", "low"));
    const evidence = { ...input, checks: [{ ...check, base, head }] };
    const result = reviewPr(evidence);
    expect(result).toMatchObject({ status: "incomplete", count: null, uncertain: 1 });
    base.findings.reverse();
    head.findings.reverse();
    expect(reviewPr(evidence)).toEqual(result);
    expect(reviewPr({ ...input, checks: [{ ...check, base: report(finding(8)), head }] }))
      .toMatchObject({ status: "incomplete", count: null, uncertain: 1 });
    const fresh = reviewPr({ ...input, checks: [{ ...check, head }] });
    expect(fresh.count).toBe(1);
    expect(fresh.summary).toContain("src/config.ts:8");
  });

  it("preserves precise locations when every added high occurrence is new", () => {
    const head = report(finding(8, "new"), finding(10, "new"), finding(11));
    const result = reviewPr({ ...input, checks: [{ ...check, base: report(finding(8)), head }] });
    expect(result.count).toBe(2);
    expect(result.summary).toContain("src/config.ts:8");
    expect(result.summary).toContain("src/config.ts:10");
    expect(result.summary).not.toContain("ambiguous");
  });

  it("reports a net increase without guessing which identical added copies are new", () => {
    const base = report({ ...finding(3, "private-id"), path: rename.base });
    const head = report(finding(10, "private-id"), finding(8, "private-id"), finding(9, "private-id"), finding(9, "private-id"));
    const evidence = { ...input, renames: [rename], checks: [{ ...check, base, head }] };
    const result = reviewPr(evidence);
    expect(result).toEqual({
      status: "review", count: 2, uncertain: 1,
      summary: "At least 2 new high-confidence findings on checked lines:\n- `policy / config-label` in `src/config.ts` (2 new, exact lines ambiguous)\n\nUp to 1 additional finding may be new. Content fingerprints cannot establish which occurrences moved.\n\nReview the original reports before merging.",
    });
    head.findings.reverse();
    expect(reviewPr(evidence)).toEqual(result);
  });

  it("reserves every possible baseline match for added high copies, separately for each check", () => {
    const base = report(finding(1), finding(2), finding(3));
    const head = report(finding(11), finding(9), finding(8), finding(10, "same", "low"), finding(10, "distinct"));
    const result = reviewPr({ ...input, checks: [
      { ...check, base, head },
      { name: "lint", base: report(finding(1)), head },
    ] });
    // Both checks independently confirm the distinct result. Only lint can prove one extra copy.
    expect(result).toMatchObject({ count: 3, uncertain: 3, status: "review" });
    expect(result.summary).toContain("Up to 3 additional findings may be new.");
    expect(result.summary).toContain("`lint / config-label` in `src/config.ts` (1 new, exact line ambiguous)");
    expect(result.summary).not.toContain("`policy / config-label` in");
    expect(result.summary).not.toMatch(/src\/config\.ts:[89]/);
    expect(result.summary.match(/src\/config\.ts:10/g)).toHaveLength(2);
  });

  it("keeps verified moves quiet but reports a producer-distinguished replacement even at the same line", () => {
    const stable = { ...check, fingerprintKind: "occurrence", base: report(finding(4), finding(4, "same", "medium")) };
    const duplicate = { ...stable, head: report(finding(10), finding(10, "same", "low")) };
    const clear = reviewPr({ ...input, checks: [stable] });
    expect(clear.status).toBe("clear");
    expect(clear).not.toHaveProperty("uncertain");
    expect(reviewPr({ ...input, checks: [duplicate] })).toEqual(clear);
    const replacement = { ...stable, base: report(finding(10)), head: report(finding(10, "new-lineage")) };
    const result = reviewPr({ ...input, checks: [replacement] });
    expect(result).toMatchObject({ status: "review", count: 1 });
    expect(result).not.toHaveProperty("uncertain");
    expect(result.summary).toContain("src/config.ts:10");
  });

  it("treats content-only matches as unresolved, even unique, shifted or at exactly the same line", () => {
    for (const previous of [1, 10]) {
      const matched = { ...check, base: report(finding(previous)) };
      const unresolved = reviewPr({ ...input, checks: [matched] });
      expect(unresolved).toEqual({
        status: "incomplete", count: null, uncertain: 1,
        summary: "Review incomplete. Up to 1 high-confidence finding on checked lines may be new. Content fingerprints cannot establish which occurrences moved. Compare the original reports.",
      });
      expect(reviewPr({ ...input, checks: [{ ...matched, fingerprintKind: "content" }] })).toEqual(unresolved);
      expect(reviewPr({ ...input, checks: [matched], changes: [] }).status).toBe("clear");
    }
  });

  it("distinguishes possible-only groups from precise results and missing evidence across checks", () => {
    const uncertain = { ...check, name: "audit", base: report(finding(8), finding(9)), head: report(finding(9), finding(8)) };
    const mixed = reviewPr({ ...input, checks: [check, uncertain] });
    expect(mixed).toMatchObject({ status: "review", count: 1, uncertain: 2 });
    expect(mixed.summary).toContain("src/config.ts:10");
    expect(mixed.summary).not.toMatch(/src\/config\.ts:[89]/);
    expect(mixed.summary).toContain("Up to 2 additional findings may be new.");
    const missing = reviewPr({ ...input, checks: [uncertain, { ...check, head: { complete: false } }] });
    expect(missing.status).toBe("incomplete");
    expect(missing).not.toHaveProperty("uncertain");
  });

  it("refuses malformed attestations and conflicting occurrence IDs even off the changes", () => {
    const original = finding(1, "private-id");
    const otherLine = finding(2, "private-id", "low");
    const otherFile = { ...original, path: "other.ts" };
    const otherRule = { ...original, rule: "other" };
    const stable = { ...check, fingerprintKind: "occurrence", base: report(original), head: report(original) };
    const invalid = [
      ...[true, null, "hash", "", {}, undefined].map(fingerprintKind => ({ ...stable, fingerprintKind })),
      ...[otherLine, otherFile, otherRule].flatMap(other => [
        { ...stable, base: report(original, other) }, { ...stable, head: report(other, original) },
      ]),
      { ...stable, head: report(otherFile) }, { ...stable, head: report(otherRule) },
    ];
    for (const bad of invalid) {
      const result = reviewPr({ ...input, checks: [bad] });
      expect(result).toMatchObject({ status: "incomplete", count: null });
      expect(result).not.toHaveProperty("uncertain");
      expect(result.summary).not.toContain("private-id");
    }
    const independent = { ...stable, name: "other", base: report(otherFile), head: report(otherFile) };
    expect(reviewPr({ ...input, checks: [stable, independent] }).status).toBe("clear");
  });

  it("counts hidden findings rather than summary rows when a file-level group overflows", () => {
    const base = report(finding(1));
    const head = report(finding(8), finding(9), finding(10), ...[1, 2, 3, 4, 5].map(n => ({ ...finding(n), path: "z" })));
    const changes = [...input.changes, { path: "z", start: 1, end: 5 }];
    const result = reviewPr({ ...input, checks: [{ ...check, base, head }], changes });
    expect(result.count).toBe(7);
    // All five exact locations precede the ambiguous group of two.
    expect(result.summary).toContain("\n\n2 more in the original reports.");
    expect(result.summary.match(/\n- /g)).toHaveLength(5);
  });

  it("scopes fingerprints to check, rule and path; sorts deterministically and limits display, not count", () => {
    const checks = [
      { ...check, name: "second", base: report(finding(10)), head: report({ ...finding(10), rule: "other" }) },
      { ...check, base: report({ ...finding(10), path: "elsewhere" }), head: report(...[9, 8, 7, 6, 5, 4].map(n => finding(n))) },
    ];
    const changes = [{ path, start: 5, end: 6 }, { path, start: 4, end: Number.MAX_SAFE_INTEGER }];
    const result = reviewPr({ ...input, changes, checks });
    checks.reverse().forEach(c => c.head.findings.reverse());
    expect(reviewPr({ ...input, changes, checks })).toEqual(result);
    expect(result.count).toBe(7);
    expect(result.summary).toContain("2 more");
    expect(result.summary.match(/\n- /g)).toHaveLength(5);
  });

  it("previews five distinct groups, combining same-location fingerprints without losing counts", () => {
    const checks = [
      { ...check, name: "audit", head: report(finding(8), finding(8, "second"), finding(8, "second"), finding(9), finding(10)) },
      { ...check, head: report(finding(8), { ...finding(8), rule: "config-scope" }, finding(9), finding(10)) },
    ];
    const result = reviewPr({ ...input, checks });
    expect(result.count).toBe(8);
    expect(result.summary.match(/\n- /g)).toHaveLength(5);
    expect(result.summary).toContain("`audit / config-label` at `src/config.ts:8` (2 findings)");
    expect(result.summary).toContain("`policy / config-label` at `src/config.ts:8`");
    expect(result.summary).toContain("`policy / config-scope` at `src/config.ts:8`");
    expect(result.summary).toContain("\n\n2 more in the original reports.\n\nReview the original reports before merging.");
    checks.reverse().forEach(c => c.head.findings.reverse());
    expect(reviewPr({ ...input, checks })).toEqual(result);
  });

  it("keeps independent ambiguous groups separate while coalescing identical exact locations", () => {
    // A missing line is not a shared location. Each fingerprint has its own lower bound.
    const base = report(finding(1, "private-x"), finding(2, "private-y"));
    const head = report(finding(8, "private-x"), finding(9, "private-x"), finding(8, "private-y"), finding(9, "private-y"));
    const checks = [
      { name: "policy", base, head: report(...head.findings, finding(10), finding(10, "private-z")) },
      { name: "audit", base: report(...base.findings), head: report(...head.findings, finding(10, "private-x")) },
    ];
    const result = reviewPr({ ...input, checks });
    expect(result.count).toBe(7);
    expect(result.summary.match(/\n- /g)).toHaveLength(5);
    expect(result.summary).toContain("`audit / config-label` in `src/config.ts` (group 1: 1 new, exact line ambiguous)");
    expect(result.summary).toContain("`audit / config-label` in `src/config.ts` (group 2: 2 new, exact lines ambiguous)");
    expect(result.summary).toContain("`policy / config-label` in `src/config.ts` (group 1: 1 new, exact line ambiguous)");
    expect(result.summary).toContain("`policy / config-label` in `src/config.ts` (group 2: 1 new, exact line ambiguous)");
    expect(result.summary).toContain("`policy / config-label` at `src/config.ts:10` (2 findings)");
    expect(result.summary).not.toMatch(/private|config\.ts:[89]|more in/);
    checks.reverse().forEach(c => { c.base.findings.reverse(); c.head.findings.reverse(); });
    expect(reviewPr({ ...input, checks })).toEqual(result);
  });

  it("limits the ambiguous preview by distinct group and counts all hidden occurrences", () => {
    const identities = ["a", "b", "c", "d", "e", "f"];
    const base = report(...identities.map(id => finding(1, id)));
    const head = report(...identities.flatMap(id => [finding(8, id), finding(9, id), finding(10, id)]));
    const result = reviewPr({ ...input, checks: [{ ...check, base, head }] });
    expect(result.count).toBe(12);
    expect(result.summary.match(/\n- /g)).toHaveLength(5);
    expect(result.summary).toContain("group 5: 2 new");
    expect(result.summary).toContain("\n\n2 more in the original reports.");
    // Even the last file alphabetically gets its precise occurrence previewed first.
    const exact = { ...finding(9, "unique"), path: "z/config.ts" };
    const changes = [...input.changes, { path: exact.path, start: 9, end: 9 }];
    const mixed = reviewPr({ ...input, changes, checks: [{ ...check, base, head: report(...head.findings, exact) }] });
    expect(mixed).toMatchObject({ status: "review", count: 13, uncertain: 6 });
    expect(mixed.summary.split("\n")[1]).toContain("`z/config.ts:9`");
    expect(mixed.summary.match(/\n- /g)).toHaveLength(5);
    expect(mixed.summary).toContain("group 4: 2 new");
    expect(mixed.summary).toContain("\n\n4 more in the original reports.");
  });

  it("keeps distinct long paths identifiable even with the same prefix and suffix", () => {
    const paths = ["east", "west"].map(region => `${"apps/".repeat(32)}${region}/${"nested/".repeat(20)}config.ts`);
    const changes = paths.map(path => ({ path, start: 9, end: 9 }));
    const head = report(...paths.map(path => ({ ...finding(9), path })));
    const result = reviewPr({ ...input, changes, checks: [{ ...check, head }] });
    const rows = result.summary.split("\n").filter(row => row.startsWith("- "));
    expect(new Set(rows).size).toBe(2);
    for (const row of rows) expect(row).toContain("config.ts:9");
  });

  it("disambiguates short labels after punctuation, Unicode and whitespace normalization", () => {
    for (const [left, right] of [["foo(bar)", "foo[bar]"], ["标签", "检查"], ["a b", "a  b"], ["name", " name "]] as const) {
      const values = [left, right];
      const paths = values.map(name => `ui/${name}`);
      const changes = paths.map(path => ({ path, start: 9, end: 9 }));
      const head = report(...paths.map(path => ({ ...finding(9), path })));
      for (const result of [
        reviewPr({ ...input, changes, checks: [{ ...check, head }] }),
        reviewPr({ ...input, checks: values.map(name => ({ ...check, name })) }),
        reviewPr({ ...input, checks: [{ ...check, head: report(...values.map(rule => ({ ...finding(9), rule }))) }] }),
      ]) {
        const rows = result.summary.split("\n").filter(row => row.startsWith("- "));
        expect(new Set(rows).size).toBe(2);
        expect(result.summary).toMatch(/~[0-9a-f]{10}/);
      }
    }
  });

  it("identifies failed checks with a bounded, sanitized label and the missing report side", () => {
    for (const side of ["head", "base"]) {
      const broken = { ...check, name: "policy`::error::@all [bad](html)", [side]: { complete: false, findings: [] } };
      const result = reviewPr({ ...input, checks: [check, broken] });
      expect(result.status).toBe("incomplete");
      expect(result.summary).toContain("policy");
      expect(result.summary).toContain(`${side} report`);
      expect(result.summary).not.toMatch(/::|@|<|\[|\]|\(|\)|``|src\/config/);
    }
  });

  it("names a missing report even when its key was omitted entirely", () => {
    const result = reviewPr({ ...input, checks: [check, { name: "lint", base: report() }] });
    expect(result.status).toBe("incomplete");
    expect(result.summary).toContain("missing head report for `lint`");
  });

  it("keeps hostile fields out of Markdown, runner commands and logs", () => {
    const hostile = "`::warning::@all <img> [link](bad)";
    const file = `src/${hostile}${"a".repeat(500)}`;
    const head = report({ ...finding(9, "private-id"), path: file, rule: hostile });
    const result = reviewPr({ ...input, changes: [{ path: file, start: 9, end: 9 }], checks: [{ ...check, name: hostile, head }] });
    expect(result.status).toBe("review");
    expect(result.summary).not.toMatch(/private-id|::|@|<|\[|\]|\(|\)|``/);
    expect(result.summary.length).toBeLessThan(300);
  });

  it("refuses missing, incomplete or malformed evidence even outside the diff and after a valid match", () => {
    const invalid: unknown[] = [null, [], {}, { ...input, complete: false }, { ...input, checks: [] },
      { ...input, changes: undefined }, { ...input, checks: [check, check] },
      { ...input, changes: [{ path, start: 2, end: 1 }] }, { ...input, changes: [{ path, start: 0, end: 1 }] },
      { ...input, checks: [{ ...check, head: { complete: true } }] },
      { ...input, checks: [{ ...check, base: { findings: [] } }] },
      { ...input, checks: [{ ...check, head: { ...check.head, complete: false } }] },
      { ...input, checks: [check, { name: "other", base: report() }] },
      { ...input, checks: [{ ...check, head: { ...check.head, truncated: true } }] },
    ];
    for (const bad of [{ line: 1.2 }, { line: Infinity }, { path: "../a" }, { path: "x//y" }, { path: "/a" },
      { path: "a\\b" }, { path: "C:/a" }, { rule: "bad\n::error::private" }, { confidence: "severe" }, { fingerprint: "" }]) {
      invalid.push({ ...input, checks: [{ ...check, head: report(finding(10), { ...finding(1000), ...bad }) }] });
    }
    for (const value of invalid) {
      const result = reviewPr(value);
      expect(result).toMatchObject({ status: "incomplete", count: null });
      expect(result.summary).not.toMatch(/private|::|src\/config/);
    }
  });
});

describe("reviewPrDetailed", () => {
  it("coalesces two new fingerprints at one exact line into one ungrouped row, as the summary does", () => {
    const at = (fingerprint: string) => ({ rule: "config-label", path: "guide.txt", line: 8, fingerprint, confidence: "high" });
    const detailed = reviewPrDetailed({ complete: true, changes: [{ path: "guide.txt", start: 8, end: 8 }],
      checks: [{ name: "policy", base: { complete: true, findings: [] }, head: { complete: true, findings: [at("one"), at("two")] } }] });
    expect(detailed.shown).toEqual([{ check: "policy", rule: "config-label", path: "guide.txt", line: 8, group: null, count: 2 }]);
    expect(detailed.report.summary).toContain("at `guide.txt:8` (2 findings)");
    expect(detailed.report.summary).not.toContain("group");
    expect(detailed.report).toEqual(reviewPr({ complete: true, changes: [{ path: "guide.txt", start: 8, end: 8 }],
      checks: [{ name: "policy", base: { complete: true, findings: [] }, head: { complete: true, findings: [at("one"), at("two")] } }] }));
  });
});
