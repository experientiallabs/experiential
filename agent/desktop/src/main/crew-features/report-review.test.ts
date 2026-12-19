import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { CrewHost } from "../crew.js";
import { CrewRosterStore } from "../crew.js";
import { CrewFeatureHost } from "./host.js";
import { reportReview } from "./report-review.js";
import type { ReportReviewResult } from "./report-review-types.js";
import { testServices } from "./services.js";

const examples = new URL("../../../../examples/cyber-pr/", import.meta.url);
let root: string;
let handlers: Map<string, (...args: unknown[]) => unknown>;
let picked: string[];
let pickFiles: ReturnType<typeof vi.fn<(options: { title: string; filters?: { name: string; extensions: string[] }[] }) => Promise<string[]>>>;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "report-review-"));
  handlers = new Map();
  picked = [];
  pickFiles = vi.fn(async (_options: { title: string; filters?: { name: string; extensions: string[] }[] }) => picked);
  const host = { changed: () => {} } as unknown as CrewHost;
  const roster = new CrewRosterStore(join(root, "crew"), host);
  const app = new CrewFeatureHost([reportReview], {
    root: join(root, "crew"), roster, emit: () => {}, listen: () => {}, handle: (channel, action) => { handlers.set(channel, action); },
    send: vi.fn(), stop: vi.fn(async () => {}), working: () => false, connectorSessions: async () => [],
    workspace: async () => ({ path: root, private: true, updatedAt: 0 }), gateway: vi.fn(), workingDirectory: vi.fn(), history: vi.fn(),
    services: testServices({ pickFiles }),
  });
  await app.start();
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

const review = (...args: unknown[]) => handlers.get("desktop:crew-report-review:review")!(...args) as Promise<ReportReviewResult>;

it("registers one fixed-purpose call that opens the main-process picker and ignores arguments", async () => {
  expect([...handlers.keys()]).toEqual(["desktop:crew-report-review:review"]);
  picked = [];
  expect(await review("/etc/passwd")).toEqual({ kind: "cancelled" });
  expect(pickFiles).toHaveBeenCalledWith({ title: "Review security reports", filters: [{ name: "Report JSON", extensions: ["json", "sarif"] }] });
});

it("returns a sanitized result for a picked SARIF pair: no contents, paths, messages or links", async () => {
  const file = join(root, "private <b>reports.json");
  const sarif = JSON.parse(await readFile(new URL("sarif-input.json", examples), "utf8"));
  sarif.checks[0].head.runs[0].tool.driver.rules[0].helpUri = "https://attacker.invalid/help";
  await writeFile(file, JSON.stringify(sarif));
  picked = [file];
  const result = await review();
  expect(result).toMatchObject({
    kind: "findings", count: 1, uncertain: 1, hidden: 0, file: expect.stringMatching(/^private \?b\?reports\.json~[0-9a-f]{10}$/),
    shown: [{ check: "atlas-policy", rule: "map-label", path: "atlas/key.txt", line: 10, group: null, count: 1 }],
    scope: { checks: ["atlas-policy"], files: 1, lines: 3, confidence: "high", base: "aaaaaaaaaaaa", head: "bbbbbbbbbbbb" },
  });
  expect(JSON.stringify(result)).not.toMatch(/report-review-|attacker|ridge symbol|crater symbol|<b>|1111111111111111/);
});

it("tells invalid, incomplete, uncertain and scoped zero results apart", async () => {
  const native = JSON.parse(await readFile(new URL("input.json", examples), "utf8"));
  const cases: [unknown | string, ReportReviewResult["kind"]][] = [
    ["not json", "invalid"],
    [JSON.stringify(native).replace('"complete":true', '"complete":false,"complete":true'), "invalid"],
    [{ ...native, checks: [{ name: "policy", base: native.checks[0].base }] }, "incomplete"],
    [{ ...native, checks: [{ ...native.checks[0], fingerprintKind: "content", base: { complete: true, findings: [{ ...native.checks[0].head.findings[2], path: "src/settings.ts" }] }, head: { complete: true, findings: [native.checks[0].head.findings[1]] } }], changes: [{ path: "src/config.ts", start: 10, end: 10 }] }, "findings"],
    [{ ...native, changes: [{ path: "src/config.ts", start: 1, end: 2 }] }, "none"],
  ];
  for (const [content, kind] of cases) {
    const file = join(root, "case.json");
    await writeFile(file, typeof content === "string" ? content : JSON.stringify(content));
    picked = [file];
    const result = await review();
    expect(result.kind).toBe(kind);
    if (result.kind === "invalid" || result.kind === "incomplete") expect(result.reason.length).toBeGreaterThan(10);
    if (result.kind === "none") expect(result.scope).toEqual({ checks: ["policy"], files: 1, lines: 2, confidence: "high", base: "aaaaaaaaaaaa", head: "bbbbbbbbbbbb" });
  }
  const sarif = JSON.parse(await readFile(new URL("sarif-input.json", examples), "utf8"));
  const file = join(root, "ambiguous.json");
  await writeFile(file, JSON.stringify({ ...sarif, changes: [{ path: "atlas/key.txt", start: 8, end: 8 }] }));
  picked = [file];
  expect(await review()).toMatchObject({ kind: "uncertain", uncertain: 1 });
});

it("keeps a failure's own text out of the window and logs it scrubbed", async () => {
  const { reviewPickedReports } = await import("./report-review.js");
  const marker = `MARKER-7f3a ghp_${"a".repeat(36)}`;
  const lines: string[] = [];
  const ctx = { app: testServices({ pickFiles: async () => { throw new Error(`dialog failed: ${marker}`); } }) };
  const failure = await reviewPickedReports(ctx, (line) => lines.push(line)).catch((error: Error) => error);
  expect(failure).toBeInstanceOf(Error);
  expect((failure as Error).message).toBe("The reports could not be reviewed.");
  expect(lines).toEqual([expect.stringContaining("MARKER-7f3a")]);
  expect(lines[0]).not.toContain("ghp_");
});
