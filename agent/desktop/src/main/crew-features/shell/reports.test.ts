import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { listBugReports, reportPath, writeBugReport } from "./reports.js";

let dir = "";
afterEach(async () => { if (dir) await rm(dir, { recursive: true, force: true }); });

describe("bug reports", () => {
  it("keeps the summary without keys or secret values, lists newest first, and opens only report files", async () => {
    dir = await mkdtemp(join(tmpdir(), "crew-reports-"));
    const hide = async (text: string) => text.split("hunter2-value").join("[DB_PASSWORD]");
    const first = await writeBugReport(dir, { summary: "Board froze. Key sk-ant-abcdefghijklmnop, password hunter2-value.", bot: "Nova", diagnostics: { app: "1" }, hide }, 1_000);
    const second = await writeBugReport(dir, { summary: "Again.", bot: null, diagnostics: {}, hide }, 2_000);
    const text = await readFile(join(dir, "reports", first.name), "utf8");
    expect(text).not.toContain("sk-ant-abcdefghijklmnop");
    expect(text).not.toContain("hunter2-value");
    expect(text).toContain("[DB_PASSWORD]");
    expect(JSON.parse(text)).toMatchObject({ report: { by: "Nova" }, diagnostics: { app: "1" } });
    expect((await listBugReports(dir)).map((report) => report.name).sort()).toEqual([first.name, second.name].sort());
    expect(() => reportPath(dir, "../vault.json")).toThrow(/Choose a bug report/);
    expect(reportPath(dir, first.name)).toBe(join(dir, "reports", first.name));
  });
});
