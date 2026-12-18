import { readFile, stat } from "node:fs/promises";
import { extname } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { decide, extract, readFields, readQuestions } from "./data-ask.js";
import { fromGrid, parseCsv, parseJson, parseJsonLines, sniffDelimiter, typed, type Dataset } from "./data-load.js";
import { parseStatement, quote, tableName, type QueryResult } from "./data-sql.js";
import { ChatDatabase, databaseFile, RESULT_ROWS } from "./data-store.js";
import { docxBlocks, pdfText, xlsxFirstSheet } from "./files-docs.js";
import { cleanRelative, confined } from "./files-paths.js";
import { teamFilesDir, writeTextAtomic } from "./knowledge-io.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "./types.js";

/** The data tools (a SQLite database per bot and per channel) and the helper-model tools. */

export const LOAD_MAX_BYTES = 50 * 1024 * 1024;
export const SHOW_MAX_ROWS = 200;
export const EXPORT_MAX_ROWS = 200_000;
export const VIEWS_KEPT = 30;
const SQLITE_MAX_TABLES = 50;
const TEXT_FILE_BYTES = 2 * 1024 * 1024;
const SHOWN_ROWS = 20;

export interface ChartSpec { type: "bar" | "line"; x: string; y: string; agg?: "count" | "sum" | "avg" | "min" | "max" }
/** A table or chart a bot put in the chat with `data_show`, kept for the card. */
export interface DataView { id: number; title: string; kind: "table" | "chart"; chart?: ChartSpec; columns: string[]; rows: unknown[][]; truncated: boolean; source: string; created: string }
export interface ViewsFile { views: DataView[] }

export const viewsFile = (plan: Pick<CrewRunPlan, "chat">) => `views-${plan.chat.kind}-${plan.chat.id}.json`;
export const databaseOf = (ctx: CrewFeatureContext, plan: Pick<CrewRunPlan, "chat">) => new ChatDatabase(databaseFile(ctx.dataDir, plan.chat));

/** Rows as a small pipe table for the model to read. */
export function formatRows(result: QueryResult, max = SHOWN_ROWS): string {
  if (!result.columns.length) return "(no columns)";
  const cell = (value: unknown) => value === null || value === undefined ? "" : String(value).replace(/\s+/g, " ").slice(0, 60);
  const lines = [result.columns.join(" | "), ...result.rows.slice(0, max).map((row) => row.map(cell).join(" | "))];
  if (result.rows.length > max) lines.push(`... ${result.rows.length - max} more rows`);
  return lines.join("\n");
}

/** A value as one CSV field. */
export const csvField = (value: unknown) => {
  const text = value === null || value === undefined ? "" : String(value);
  return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
};

/** The file a tool names, in the bot's working folder or the team folder. */
async function sourcePath(ctx: CrewFeatureContext, plan: CrewRunPlan, path: unknown, folder: unknown): Promise<{ absolute: string; relative: string }> {
  const relative = cleanRelative(path, "path");
  if (!relative) throw new Error("Give a file path.");
  const root = folder === "team" ? teamFilesDir(ctx) : await ctx.app.workingDirectory(plan.conversationId);
  return { absolute: await confined(root, relative), relative };
}

type Kind = "csv" | "tsv" | "json" | "jsonl" | "xlsx" | "sqlite";
export function kindOf(path: string, kind: unknown): Kind {
  if (typeof kind === "string" && kind !== "auto") {
    if (["csv", "tsv", "json", "jsonl", "xlsx", "sqlite"].includes(kind)) return kind as Kind;
    throw new Error("kind is auto, csv, tsv, json, jsonl, xlsx or sqlite.");
  }
  const extension = extname(path).slice(1).toLowerCase();
  const byExtension: Record<string, Kind> = { csv: "csv", tsv: "tsv", tab: "tsv", json: "json", jsonl: "jsonl", ndjson: "jsonl", xlsx: "xlsx", sqlite: "sqlite", sqlite3: "sqlite", db: "sqlite" };
  const found = byExtension[extension];
  if (!found) throw new Error("Load a CSV, TSV, JSON, JSON Lines, Excel (.xlsx) or SQLite file.");
  return found;
}

/** A SQLite file's tables (read-only), each as a dataset. */
function sqliteTables(path: string): { name: string; data: Dataset }[] {
  const source = new DatabaseSync(path, { readOnly: true });
  try {
    const names = (source.prepare("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' ORDER BY name").all() as { name: string }[]).map((row) => row.name);
    if (names.length > SQLITE_MAX_TABLES) throw new Error(`The database has more than ${SQLITE_MAX_TABLES} tables.`);
    return names.map((name) => {
      const statement = source.prepare(`SELECT * FROM ${quote(name)} LIMIT 500001`);
      statement.setReturnArrays(true);
      const columns = statement.columns().map((column) => column.name);
      const rows = (statement.all() as unknown as unknown[][]).map((row) => row.map((value) => value === null ? null : value instanceof Uint8Array ? `<${value.byteLength} bytes>` : String(value)));
      const truncated = rows.length > 500_000;
      return { name, data: typed(columns.map((column, index) => column || `column_${index + 1}`), truncated ? rows.slice(0, 500_000) : rows, truncated) };
    });
  } finally {
    source.close();
  }
}

/** The source of a show or export: a table or result name, or one query. */
function sourceSql(args: Record<string, unknown>): { sql: string; label: string } {
  if (typeof args.sql === "string" && args.sql.trim()) {
    const statement = parseStatement(args.sql);
    if (statement.kind !== "read") throw new Error("Give a query (SELECT, WITH or VALUES) here.");
    return { sql: statement.sql, label: "query" };
  }
  const table = tableName(args.table, "table or result name");
  return { sql: `SELECT * FROM ${quote(table)}`, label: table };
}

/** The query that draws a chart from a source. */
export function chartSql(source: string, chart: ChartSpec, limit: number): string {
  const x = quote(chart.x);
  if (chart.agg) {
    const y = chart.agg === "count" ? "count(*)" : `${chart.agg}(${quote(chart.y)})`;
    return `SELECT ${x} AS ${quote(chart.x)}, ${y} AS ${quote(chart.agg === "count" ? "count" : chart.y)} FROM (${source}) GROUP BY ${x} ORDER BY ${x} LIMIT ${limit}`;
  }
  return `SELECT ${x}, ${quote(chart.y)} FROM (${source}) LIMIT ${limit}`;
}

function readChart(value: unknown): ChartSpec {
  const chart = (value ?? {}) as Record<string, unknown>;
  const type = chart.type ?? "bar";
  if (type !== "bar" && type !== "line") throw new Error("chart.type is bar or line.");
  if (typeof chart.x !== "string" || !chart.x.trim()) throw new Error("chart.x names the column along the bottom.");
  const agg = chart.agg;
  if (agg !== undefined && !["count", "sum", "avg", "min", "max"].includes(agg as string)) throw new Error("chart.agg is count, sum, avg, min or max.");
  if (agg !== "count" && (typeof chart.y !== "string" || !chart.y.trim())) throw new Error("chart.y names the column of values.");
  return { type, x: chart.x.trim(), y: typeof chart.y === "string" ? chart.y.trim() : "count", ...(agg ? { agg: agg as ChartSpec["agg"] } : {}) };
}

/** Text a file holds, for `extract`: plain text, PDF or Word. Pictures are not read yet. */
async function fileText(absolute: string, relative: string): Promise<string> {
  const extension = extname(relative).slice(1).toLowerCase();
  if (["png", "jpg", "jpeg", "webp", "gif"].includes(extension)) throw new Error("Reading values out of pictures is not available yet. Give the text instead.");
  const info = await stat(absolute);
  if (info.size > LOAD_MAX_BYTES) throw new Error("The file is larger than 50 MB.");
  const bytes = await readFile(absolute);
  if (extension === "pdf") return pdfText(bytes).text;
  if (extension === "docx") return docxBlocks(bytes).map((block) => block.text).join("\n");
  if (info.size > TEXT_FILE_BYTES) throw new Error("Text files are read up to 2 MB.");
  return bytes.toString("utf8");
}

const FOLDER = { type: "string", enum: ["working", "team"], description: "working (your folder, the default) or team (the shared team folder)." };
const SOURCE = {
  table: { type: "string", description: "A table or saved result name." },
  sql: { type: "string", description: "Or one query (SELECT, WITH or VALUES)." },
};

export function dataTools(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool[] {
  const db = () => databaseOf(ctx, plan);
  return [
    {
      name: "data_load",
      description: "Load a data file into a table of your database (one SQLite database per bot, and one per channel): CSV, TSV, JSON (a list of records), JSON Lines, Excel .xlsx (first sheet, up to 2,000 rows) or a SQLite file (every table, read only). Column types are inferred.",
      parameters: {
        type: "object",
        properties: {
          source: { type: "string", description: "Path of the file in the folder." }, folder: FOLDER,
          name: { type: "string", description: "Table name; defaults to the file name." },
          kind: { type: "string", enum: ["auto", "csv", "tsv", "json", "jsonl", "xlsx", "sqlite"] },
          replace: { type: "boolean", description: "Load over an existing table of that name." },
        },
        required: ["source"], additionalProperties: false,
      },
      readOnly: false, approval: "never",
      run: async (args) => {
        const { absolute, relative } = await sourcePath(ctx, plan, args.source, args.folder);
        const info = await stat(absolute).catch(() => null);
        if (!info?.isFile()) throw new Error(`There is no file at ${relative}.`);
        if (info.size > LOAD_MAX_BYTES) throw new Error("Data files are loaded up to 50 MB.");
        const kind = kindOf(relative, args.kind);
        const base = tableName(typeof args.name === "string" && args.name.trim() ? args.name : relative.replace(/^.*\//, "").replace(/\.[^.]+$/, ""), "table name");
        const replace = args.replace === true;
        if (kind === "sqlite") {
          const tables = sqliteTables(absolute);
          if (!tables.length) throw new Error("The database has no tables.");
          const lines: string[] = [];
          for (const table of tables) {
            const name = tableName(`${base}_${table.name}`);
            const rows = await db().write(name, table.data, replace);
            lines.push(`${name}: ${rows.toLocaleString("en-US")} rows, columns ${table.data.columns.join(", ")}${table.data.truncated ? " (first 500,000 rows)" : ""}`);
          }
          return `Loaded ${relative}:\n${lines.join("\n")}`;
        }
        const bytes = await readFile(absolute);
        const data = kind === "xlsx" ? fromGrid(xlsxFirstSheet(bytes).table.rows)
          : kind === "json" ? parseJson(bytes.toString("utf8"))
          : kind === "jsonl" ? parseJsonLines(bytes.toString("utf8"))
          : parseCsv(bytes.toString("utf8"), kind === "tsv" ? "\t" : sniffDelimiter(bytes.toString("utf8", 0, 64 * 1024)));
        const rows = await db().write(base, data, replace);
        return `Loaded ${relative} into table ${base}: ${rows.toLocaleString("en-US")} rows${data.truncated ? " (the first rows only; the file has more)" : ""}.\nColumns: ${data.columns.map((column, index) => `${column} ${data.types[index]}`).join(", ")}`;
      },
    },
    {
      name: "data_describe",
      description: "Describe your database: with no target, every table, view and saved result with its columns and row count; with a table or result name, its columns, row count and first rows; with a query, its columns and first rows.",
      parameters: { type: "object", properties: { target: { type: "string", description: "A table or result name, or a SELECT." } }, additionalProperties: false },
      readOnly: true, approval: "never",
      run: async (args, call) => {
        const database = db();
        if (typeof args.target !== "string" || !args.target.trim()) {
          const tables = await database.tables();
          if (!tables.length) return "The database is empty. Load a file with data_load.";
          return tables.map((table) => `${table.name} (${table.kind}${table.rows === null ? "" : `, ${table.rows.toLocaleString("en-US")} rows`}): ${table.columns.map((column) => `${column.name} ${column.type}`).join(", ")}`).join("\n");
        }
        if (/^\s*(select|with|values)\b/i.test(args.target)) {
          const statement = parseStatement(args.target);
          return `First rows:\n${formatRows(await database.query(statement.sql, 5, call.signal))}`;
        }
        const name = tableName(args.target, "table");
        const table = (await database.tables()).find((entry) => entry.name === name);
        if (!table) throw new Error(`There is no table named ${name}.`);
        const result = table.kind === "result" ? await database.result(name) : null;
        return [
          `${name} (${table.kind}${table.rows === null ? "" : `, ${table.rows.toLocaleString("en-US")} rows`})${result ? ` from: ${result.sql}` : ""}`,
          `Columns: ${table.columns.map((column) => `${column.name} ${column.type}`).join(", ")}`,
          `First rows:\n${formatRows(await database.query(`SELECT * FROM ${quote(name)} LIMIT 5`, 5, call.signal))}`,
        ].join("\n");
      },
    },
    {
      name: "data_sql",
      description: `Run one SQLite statement on your database. A query (SELECT, WITH, VALUES) is saved as a result table (result_1, result_2, ... or the name you give; up to ${RESULT_ROWS.toLocaleString("en-US")} rows) and its first rows are returned. The only writes allowed are CREATE TABLE name AS SELECT ... and CREATE VIEW name AS SELECT .... Stopped after 20 seconds.`,
      parameters: {
        type: "object",
        properties: { sql: { type: "string" }, limit: { type: "integer", minimum: 1, maximum: RESULT_ROWS }, name: { type: "string", description: "Save the result under this name instead." } },
        required: ["sql"], additionalProperties: false,
      },
      readOnly: false, approval: "never",
      run: async (args, call) => {
        const statement = parseStatement(args.sql);
        const database = db();
        if (statement.kind === "create") {
          if (await database.exists(statement.name)) throw new Error(`A table named ${statement.name} exists. Pick another name.`);
          await database.create(statement.sql, call.signal);
          const made = (await database.tables()).find((table) => table.name === statement.name);
          return `Created ${statement.object} ${statement.name}${made?.rows === null || !made ? "" : ` (${made.rows.toLocaleString("en-US")} rows)`}.`;
        }
        const cap = typeof args.limit === "number" && args.limit > 0 ? Math.min(Math.floor(args.limit), RESULT_ROWS) : RESULT_ROWS;
        const result = await database.query(statement.sql, cap, call.signal);
        const name = typeof args.name === "string" && args.name.trim() ? tableName(args.name) : undefined;
        if (name && await database.exists(name)) throw new Error(`A table named ${name} exists. Pick another name.`);
        const saved = await database.saveResult(statement.sql, result, name);
        return `Saved as ${saved.name}: ${saved.rows.toLocaleString("en-US")} rows${saved.truncated ? ` (the first ${cap.toLocaleString("en-US")}; the query has more)` : ""}.\n${formatRows(result)}`;
      },
    },
    {
      name: "data_show",
      description: `Show a table or a chart to the user in the chat. Give a table or result name, or a query. A chart is a bar or line chart of one column of values (y) along another (x), optionally aggregated per x. At most ${SHOW_MAX_ROWS} rows or points.`,
      parameters: {
        type: "object",
        properties: {
          ...SOURCE,
          kind: { type: "string", enum: ["table", "chart"] },
          title: { type: "string" },
          chart: {
            type: "object",
            properties: { type: { type: "string", enum: ["bar", "line"] }, x: { type: "string" }, y: { type: "string" }, agg: { type: "string", enum: ["count", "sum", "avg", "min", "max"] } },
            required: ["x"], additionalProperties: false,
          },
          limit: { type: "integer", minimum: 1, maximum: SHOW_MAX_ROWS },
        },
        additionalProperties: false,
      },
      readOnly: true, approval: "never",
      run: async (args, call) => {
        const source = sourceSql(args);
        const kind = args.kind === "chart" || (args.kind === undefined && args.chart !== undefined) ? "chart" : "table";
        const limit = typeof args.limit === "number" && args.limit > 0 ? Math.min(Math.floor(args.limit), SHOW_MAX_ROWS) : SHOW_MAX_ROWS;
        const chart = kind === "chart" ? readChart(args.chart) : undefined;
        const result = await db().query(chart ? chartSql(source.sql, chart, limit) : `SELECT * FROM (${source.sql}) LIMIT ${limit}`, limit, call.signal);
        if (chart && result.rows.length && result.rows.every((row) => typeof row[1] !== "number")) throw new Error(`Column ${chart.agg === "count" ? "count" : chart.y} has no numbers to chart.`);
        const stored = await ctx.readJson<ViewsFile>(viewsFile(plan), { views: [] });
        const id = (stored.views.at(-1)?.id ?? 0) + 1;
        const title = typeof args.title === "string" && args.title.trim() ? args.title.trim().slice(0, 120) : source.label === "query" ? "Query" : source.label;
        const view: DataView = { id, title, kind, ...(chart ? { chart } : {}), columns: result.columns, rows: result.rows, truncated: result.truncated, source: source.sql, created: new Date().toISOString() };
        await ctx.writeJson(viewsFile(plan), { views: [...stored.views, view].slice(-VIEWS_KEPT) } satisfies ViewsFile);
        return `Shown view ${id}: ${title} (${chart ? `${chart.type} chart, ${result.rows.length} points` : `table, ${result.rows.length} rows`}).`;
      },
    },
    {
      name: "data_export",
      description: `Write a table, saved result or query to a CSV or JSON file in your working folder (up to ${EXPORT_MAX_ROWS.toLocaleString("en-US")} rows). Answers the file's path.`,
      parameters: {
        type: "object",
        properties: { ...SOURCE, format: { type: "string", enum: ["csv", "json"] }, path: { type: "string", description: "Path in your working folder; defaults to exports/<name>.<format>." } },
        required: ["format"], additionalProperties: false,
      },
      readOnly: false, approval: "never",
      run: async (args, call) => {
        const format = args.format === "json" ? "json" : args.format === "csv" ? "csv" : null;
        if (!format) throw new Error("format is csv or json.");
        const source = sourceSql(args);
        const result = await db().query(source.sql, EXPORT_MAX_ROWS, call.signal);
        const target = typeof args.path === "string" && args.path.trim() ? args.path.trim().replace(/\.(csv|json)$/i, "") + `.${format}` : `exports/${source.label}.${format}`;
        const relative = cleanRelative(target, "path");
        const absolute = await confined(await ctx.app.workingDirectory(plan.conversationId), relative);
        const text = format === "csv"
          ? [result.columns.map(csvField).join(","), ...result.rows.map((row) => row.map(csvField).join(","))].join("\n") + "\n"
          : `${JSON.stringify(result.rows.map((row) => Object.fromEntries(result.columns.map((column, index) => [column, row[index] ?? null]))), null, 2)}\n`;
        await writeTextAtomic(absolute, text);
        return `Exported ${result.rows.length.toLocaleString("en-US")} rows to ${relative}${result.truncated ? ` (the first ${EXPORT_MAX_ROWS.toLocaleString("en-US")})` : ""}.`;
      },
    },
    {
      name: "decide",
      description: "Ask a separate judging model typed questions about a situation and get probabilities back (it cannot act or give instructions). Questions are yesno, choice (with options) or score (1 to 5). Up to 8 at once.",
      parameters: {
        type: "object",
        properties: {
          state: { type: "string", description: "The situation, in full." },
          questions: {
            type: "array", minItems: 1, maxItems: 8,
            items: { type: "object", properties: { id: { type: "string" }, kind: { type: "string", enum: ["yesno", "choice", "score"] }, question: { type: "string" }, options: { type: "array", items: { type: "string" } } }, required: ["question"], additionalProperties: false },
          },
        },
        required: ["state", "questions"], additionalProperties: false,
      },
      readOnly: true, approval: "never",
      run: async (args, call) => {
        if (typeof args.state !== "string" || !args.state.trim()) throw new Error("Describe the situation in state.");
        const questions = readQuestions(args.questions);
        const answers = await decide(await ctx.app.gateway(), { state: args.state, questions, model: plan.speaker.model, signal: call.signal });
        return JSON.stringify(answers);
      },
    },
    {
      name: "extract",
      description: "Read typed values out of a text or a file of your working folder (text, PDF or Word) with a separate reading model. Each field is string, number, date (YYYY-MM-DD), boolean or enum (with options); a value the text does not state is null. Not for sums or totals over many rows: load the data and use data_sql for those.",
      parameters: {
        type: "object",
        properties: {
          fields: {
            type: "array", minItems: 1, maxItems: 30,
            items: { type: "object", properties: { name: { type: "string" }, type: { type: "string", enum: ["string", "number", "date", "boolean", "enum"] }, options: { type: "array", items: { type: "string" } }, description: { type: "string" } }, required: ["name"], additionalProperties: false },
          },
          text: { type: "string" },
          file: { type: "string", description: "Path in your working folder, instead of text." },
        },
        required: ["fields"], additionalProperties: false,
      },
      readOnly: true, approval: "never",
      run: async (args, call) => {
        const fields = readFields(args.fields);
        let text = typeof args.text === "string" ? args.text : "";
        if (typeof args.file === "string" && args.file.trim()) {
          const { absolute, relative } = await sourcePath(ctx, plan, args.file, "working");
          text = await fileText(absolute, relative);
        }
        if (!text.trim()) throw new Error("Give the text, or a file to read it from.");
        return JSON.stringify(await extract(await ctx.app.gateway(), { text, fields, model: plan.speaker.model, signal: call.signal }));
      },
    },
  ];
}
