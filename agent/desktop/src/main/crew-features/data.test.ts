import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { CrewBot, CrewChannel } from "../../shared.js";
import type { CrewRunPlan } from "../crew.js";
import { coerce, normalize, readFields, readQuestions } from "./data-ask.js";
import { columnNames, parseCsv, parseJson, parseJsonLines, sniffDelimiter } from "./data-load.js";
import { maskSql, parseStatement, runInWorker, tableName } from "./data-sql.js";
import { chartSql, csvField, kindOf } from "./data-tools.js";
import { data, type DataApi } from "./data.js";
import type { CrewFeatureContext, CrewTool } from "./types.js";
import { testServices } from "./services.js";
import { unusedContext } from "./context.fixture.js";
import { textOf } from "./context.fixture.js";

let root: string;
let ctx: CrewFeatureContext;
const bot = { id: "b0b0b0b0-0000-4000-8000-000000000001", name: "Nova", model: "experiential-large", extensions: {} } as unknown as CrewBot;
const channel = { id: "c0c0c0c0-0000-4000-8000-000000000002", name: "Launch", extensions: {} } as unknown as CrewChannel;
const plan: CrewRunPlan = { chat: { kind: "bot", id: bot.id }, conversationId: "conv-nova", prompt: "", speaker: bot, teammates: [] };
const tools = () => new Map(data.tools!(plan, ctx).map((tool) => [tool.name, tool]));
const run = (name: string, args: Record<string, unknown>) => Promise.resolve((tools().get(name) as CrewTool).run(args, { plan, signal: new AbortController().signal }));
const handler = <K extends keyof DataApi>(name: K) => (...args: unknown[]) => (data.handlers![name] as (c: CrewFeatureContext, ...rest: unknown[]) => unknown)(ctx, ...args) as ReturnType<DataApi[K]>;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-data-"));
  const dataDir = join(root, "crew", "data");
  await mkdir(join(root, "work"), { recursive: true });
  ctx = {
    ...unusedContext(),
    id: "data", dataDir,
    readJson: async (file, fallback) => { try { return JSON.parse(await readFile(join(dataDir, file), "utf8")); } catch { return fallback; } },
    writeJson: async (file, value) => { await mkdir(dataDir, { recursive: true }); await writeFile(join(dataDir, file), JSON.stringify(value)); },
    roster: () => ({ version: 2, bots: [bot], channels: [channel] }) as never,
    chatFor: (id) => id === "conv-nova" ? { kind: "bot", id: bot.id } : null,
    setExtension: async () => {}, emit: () => {}, send: async () => ({}) as never,
    app: testServices({
      workingDirectory: async () => join(root, "work"),
      gateway: async () => ({ baseUrl: "http://gw.test/v1", apiKey: "xpl_test_key_0000" }),
      skillLibrary: {} as never, reveal: async () => {}, openPath: async () => {}, pickFiles: async () => [], pickSaveTarget: async () => null, confirm: async () => true,
    }),
  };
});
afterEach(async () => { vi.unstubAllGlobals(); await rm(root, { recursive: true, force: true }); });

describe("SQL rules", () => {
  it("allows queries and CREATE ... AS only, one statement at a time", () => {
    expect(parseStatement(" select 1; ")).toEqual({ kind: "read", sql: "select 1" });
    expect(parseStatement("WITH a AS (SELECT 1) SELECT * FROM a")).toMatchObject({ kind: "read" });
    expect(parseStatement("-- note\nCREATE VIEW top_regions AS SELECT 1")).toMatchObject({ kind: "create", object: "view", name: "top_regions" });
    expect(parseStatement('create table "monthly" as with x as (select 1) select * from x')).toMatchObject({ kind: "create", object: "table", name: "monthly" });
    expect(() => parseStatement("select 1; drop table t")).toThrow("Run one statement at a time.");
    expect(parseStatement("select ';' as semicolon")).toMatchObject({ kind: "read" });
    for (const bad of ["drop table t", "insert into t values (1)", "attach database 'x' as y", "pragma writable_schema = 1", "create table t (a)", "create temp table t as select 1"]) {
      expect(() => parseStatement(bad)).toThrow(/allowed|write to the database/);
    }
    expect(() => parseStatement('create table "My Table" as select 1')).toThrow("Name new tables and views with lowercase letters");
    expect(maskSql("select 'a -- b' /* c */ from t")).toBe("select '______'         from t");
    expect(() => parseStatement("select 'open")).toThrow("A quote in the SQL never closes.");
    expect(tableName("2024 Sales!")).toBe("t_2024_sales");
    expect(() => tableName("sqlite_master")).toThrow("reserved");
  });

  it("stops a slow query and refuses writes on the read-only connection", async () => {
    const path = join(root, "slow.sqlite");
    new DatabaseSync(path).close();
    await expect(runInWorker(path, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n", { mode: "read", rowCap: 1, timeoutMs: 300 }))
      .rejects.toThrow("The query took longer than 0 seconds and was stopped.");
    await expect(runInWorker(path, "WITH x AS (SELECT 1) INSERT INTO nope SELECT * FROM x", { mode: "read", rowCap: 1 })).rejects.toThrow();
  });
});

describe("loaders", () => {
  it("reads CSV, JSON and JSON Lines with inferred types", () => {
    const csv = parseCsv('Region,Units,Price,Note\nNorth,3,1.5,"a, b"\nSouth,,2,\n', ",");
    expect(csv).toMatchObject({ columns: ["region", "units", "price", "note"], types: ["TEXT", "INTEGER", "REAL", "TEXT"] });
    expect(csv.rows).toEqual([["North", 3, 1.5, "a, b"], ["South", null, 2, null]]);
    expect(sniffDelimiter("a;b;c\n1;2;3")).toBe(";");
    expect(parseJson('{"items":[{"a":1},{"a":2,"b":{"c":1}}]}')).toMatchObject({ columns: ["a", "b"], rows: [[1, null], [2, '{"c":1}']] });
    expect(parseJsonLines('{"x":"1"}\n\n{"x":"2.5"}')).toMatchObject({ types: ["REAL"], rows: [[1], [2.5]] });
    expect(columnNames(["Name", "name", "", "1st"])).toEqual(["name", "name_2", "column_3", "c_1st"]);
    expect(kindOf("a/b.ndjson", "auto")).toBe("jsonl");
    expect(() => kindOf("a.pdf", undefined)).toThrow(/Load a CSV/);
  });
});

describe("data tools", () => {
  const sales = "region,month,units\nNorth,2026-01,3\nSouth,2026-01,5\nNorth,2026-02,4\nSouth,2026-02,1\n";

  it("loads a CSV, queries it into a result, shows a chart and exports a CSV", async () => {
    await writeFile(join(root, "work", "sales.csv"), sales);
    expect(await run("data_load", { source: "sales.csv" })).toBe("Loaded sales.csv into table sales: 4 rows.\nColumns: region TEXT, month TEXT, units INTEGER");
    await expect(run("data_load", { source: "sales.csv" })).rejects.toThrow("A table named sales exists. Pass replace: true");
    const answer = await run("data_sql", { sql: "SELECT region, sum(units) AS units FROM sales GROUP BY region ORDER BY region" });
    expect(answer).toBe("Saved as result_1: 2 rows.\nregion | units\nNorth | 7\nSouth | 6");
    expect(await run("data_sql", { sql: "create table big as select * from sales where units > 2" })).toBe("Created table big (3 rows).");
    await expect(run("data_sql", { sql: "delete from sales" })).rejects.toThrow(/allowed/);
    expect(await run("data_describe", {})).toContain("result_1 (result, 2 rows): region ANY, units ANY");
    expect(await run("data_describe", { target: "result_1" })).toContain("from: SELECT region, sum(units)");

    expect(await run("data_show", { table: "sales", chart: { type: "bar", x: "region", y: "units", agg: "sum" }, title: "Units by region" })).toBe("Shown view 1: Units by region (bar chart, 2 points).");
    const view = await handler("view")("conv-nova", 1);
    expect(view).toMatchObject({ kind: "chart", chart: { type: "bar", x: "region", y: "units", agg: "sum" }, columns: ["region", "units"], rows: [["North", 7], ["South", 6]] });
    await expect(run("data_show", { table: "sales", chart: { x: "region", y: "month" } })).rejects.toThrow("Column month has no numbers to chart.");

    expect(await run("data_export", { table: "result_1", format: "csv" })).toBe("Exported 2 rows to exports/result_1.csv.");
    expect(await readFile(join(root, "work", "exports", "result_1.csv"), "utf8")).toBe("region,units\nNorth,7\nSouth,6\n");
    expect(await run("data_export", { sql: "select 'a,\"b' as v", format: "json", path: "out/v" })).toBe("Exported 1 rows to out/v.json.");
    expect(JSON.parse(await readFile(join(root, "work", "out", "v.json"), "utf8"))).toEqual([{ v: 'a,"b' }]);
    await expect(run("data_export", { table: "sales", format: "csv", path: "../x" })).rejects.toThrow();

    const db = join(root, "crew", "data", `bot-${bot.id}.sqlite`);
    expect((await stat(db)).mode & 0o777).toBe(0o600);
    expect((await handler("tables")({ kind: "bot", id: bot.id })).map((table) => [table.name, table.kind])).toEqual([["big", "table"], ["result_1", "result"], ["sales", "table"]]);
    expect((await handler("preview")({ kind: "bot", id: bot.id }, "sales")).rows[0]).toEqual(["North", "2026-01", 3]);
    expect(await handler("remove")({ kind: "bot", id: bot.id }, "big")).toBe(true);
    await expect(handler("tables")({ kind: "bot", id: "gone" })).rejects.toThrow("no longer exists");
  });

  it("loads every table of a SQLite file, read only", async () => {
    const source = new DatabaseSync(join(root, "work", "shop.db"));
    source.exec("CREATE TABLE items (name TEXT, price REAL); INSERT INTO items VALUES ('pen', 1.5), ('cup', 4)");
    source.close();
    expect(await run("data_load", { source: "shop.db", name: "shop" })).toBe("Loaded shop.db:\nshop_items: 2 rows, columns name, price");
    expect(await run("data_sql", { sql: "select sum(price) as total from shop_items" })).toContain("5.5");
  });

  it("keeps the tool list the same whatever the data", async () => {
    const before = JSON.stringify(data.tools!(plan, ctx).map(({ name, description, parameters }) => ({ name, description, parameters })));
    await writeFile(join(root, "work", "sales.csv"), sales);
    await run("data_load", { source: "sales.csv" });
    expect(JSON.stringify(data.tools!(plan, ctx).map(({ name, description, parameters }) => ({ name, description, parameters })))).toBe(before);
    for (const tool of data.tools!(plan, ctx)) expect(tool.approval).toBe("never");
  });
});

describe("decide and extract", () => {
  function helper(answer: unknown) {
    const bodies: Record<string, unknown>[] = [];
    vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
      if (url.endsWith("/models")) return new Response(JSON.stringify({ data: [{ id: "experiential-large" }, { id: "experiential-small" }] }));
      bodies.push(JSON.parse(String(init!.body)));
      return new Response(`data: ${JSON.stringify({ choices: [{ delta: { content: "```json\n" + JSON.stringify(answer) + "\n```" } }] })}\n\ndata: [DONE]\n\n`);
    });
    return bodies;
  }

  it("extracts typed fields from a file, null where absent", async () => {
    await writeFile(join(root, "work", "invoice.txt"), "Invoice 42 from Acme, due 2026-01-31, total $1,250.00");
    const bodies = helper({ vendor: "Acme", total: "$1,250.00", due: "2026-01-31", paid: "no", currency: "usd", notes: "", extra: 1 });
    const answer = JSON.parse(textOf(await run("extract", { file: "invoice.txt", fields: [
      { name: "vendor" }, { name: "total", type: "number" }, { name: "due", type: "date" }, { name: "paid", type: "boolean" },
      { name: "currency", type: "enum", options: ["USD", "EUR"] }, { name: "notes" }, { name: "po_number" },
    ] })));
    expect(answer).toEqual({ vendor: "Acme", total: 1250, due: "2026-01-31", paid: false, currency: "USD", notes: null, po_number: null });
    expect(bodies[0]).toMatchObject({ model: "experiential-small", response_format: { type: "json_object" } });
    expect(JSON.stringify(bodies[0]!.messages)).toContain("Invoice 42 from Acme");
    await expect(run("extract", { fields: [{ name: "x" }], file: "photo.png" })).rejects.toThrow();
    await expect(run("extract", { fields: [{ name: "x", type: "money" }], text: "t" })).rejects.toThrow("type is string, number, date, boolean or enum");
  });

  it("answers probabilities only, normalized per question", async () => {
    helper({ ship: { yes: 3, no: 1 }, plan: { A: 0.2, B: 0.6, C: 0 }, risk: { "1": 0, "4": 1 } });
    const answer = JSON.parse(textOf(await run("decide", { state: "Tests pass; one flaky.", questions: [
      { id: "ship", kind: "yesno", question: "Ship today?" }, { id: "plan", kind: "choice", question: "Which plan?", options: ["A", "B", "C"] }, { id: "risk", kind: "score", question: "Risk?" },
    ] })));
    expect(answer).toEqual({ ship: { yes: 0.75, no: 0.25 }, plan: { A: 0.25, B: 0.75, C: 0 }, risk: { "1": 0, "2": 0, "3": 0, "4": 1, "5": 0 } });
    expect(() => readQuestions([{ kind: "choice", question: "x", options: ["only"] }])).toThrow("a choice needs at least two options");
    expect(normalize({ id: "q", kind: "yesno", question: "q", options: [] }, 0.9)).toEqual({ yes: 0.9, no: 0.1 });
    expect(normalize({ id: "q", kind: "yesno", question: "q", options: [] }, "maybe")).toBeNull();
  });

  it("coerces values to their field types", () => {
    const [date] = readFields([{ name: "d", type: "date" }]);
    expect(coerce(date!, "2026-02-30")).toBeNull();
    expect(coerce(date!, "2026-02-03T10:00")).toBe("2026-02-03");
    expect(csvField('a"b')).toBe('"a""b"');
    expect(chartSql("SELECT * FROM t", { type: "bar", x: "r", y: "u", agg: "count" }, 5)).toBe('SELECT "r" AS "r", count(*) AS "count" FROM (SELECT * FROM t) GROUP BY "r" ORDER BY "r" LIMIT 5');
  });
});
