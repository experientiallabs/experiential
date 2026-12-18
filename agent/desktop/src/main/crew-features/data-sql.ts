import { Worker } from "node:worker_threads";

/**
 * The SQL rules of the data tools, and the bounded runner. A bot's SQL runs in a worker thread on
 * a read-only connection (or, for `CREATE TABLE/VIEW ... AS`, a writable one), so a slow query is
 * stopped at the time limit and a statement can never write anything else.
 */

export const QUERY_TIMEOUT_MS = 20_000;
export const SQL_MAX_CHARS = 100_000;

export type Statement =
  | { kind: "read"; sql: string }
  | { kind: "create"; sql: string; object: "table" | "view"; name: string };

const KEYWORDS = new Set(["select", "with", "values", "create"]);

/** `name` as a safe table name: lowercase letters, digits and underscores, not starting with a digit or `sqlite_`. */
export function tableName(value: unknown, label = "name"): string {
  if (typeof value !== "string") throw new Error(`Give a ${label}.`);
  const clean = value.trim().toLowerCase().replace(/[^a-z0-9_]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 60);
  if (!clean) throw new Error(`Give a ${label} made of letters and digits.`);
  const name = /^[0-9]/.test(clean) ? `t_${clean}` : clean;
  if (name.startsWith("sqlite_") || name.startsWith("_")) throw new Error(`"${name}" is a reserved name.`);
  return name;
}

/** A double-quoted identifier. */
export const quote = (name: string) => `"${name.replace(/"/g, '""')}"`;

/**
 * Strips comments and blanks out string literals and quoted identifiers, keeping positions, so
 * keywords and semicolons can be found without being fooled by text inside quotes.
 */
export function maskSql(sql: string): string {
  let out = "";
  for (let at = 0; at < sql.length;) {
    const char = sql[at]!;
    const next = sql[at + 1];
    if (char === "-" && next === "-") {
      const end = sql.indexOf("\n", at);
      const stop = end === -1 ? sql.length : end;
      out += " ".repeat(stop - at);
      at = stop;
    } else if (char === "/" && next === "*") {
      const end = sql.indexOf("*/", at + 2);
      const stop = end === -1 ? sql.length : end + 2;
      out += " ".repeat(stop - at);
      at = stop;
    } else if (char === "'" || char === '"' || char === "`" || char === "[") {
      const close = char === "[" ? "]" : char;
      let stop = at + 1;
      while (stop < sql.length) {
        if (sql[stop] === close) {
          if (close !== "]" && sql[stop + 1] === close) { stop += 2; continue; }
          break;
        }
        stop += 1;
      }
      if (stop >= sql.length) throw new Error("A quote in the SQL never closes.");
      out += char + "_".repeat(stop - at - 1) + close;
      at = stop + 1;
    } else {
      out += char;
      at += 1;
    }
  }
  return out;
}

/**
 * Reads one statement: a query (SELECT, WITH, VALUES) or `CREATE [TEMP] TABLE|VIEW [IF NOT EXISTS]
 * name AS ...`. Anything else, or more than one statement, is refused.
 */
export function parseStatement(input: unknown): Statement {
  if (typeof input !== "string" || !input.trim()) throw new Error("Give one SQL statement.");
  if (input.length > SQL_MAX_CHARS) throw new Error(`SQL is limited to ${SQL_MAX_CHARS.toLocaleString("en-US")} characters.`);
  const masked = maskSql(input);
  const semicolon = masked.indexOf(";");
  let sql = input;
  if (semicolon !== -1) {
    if (masked.slice(semicolon + 1).replace(/;/g, "").trim()) throw new Error("Run one statement at a time.");
    sql = input.slice(0, semicolon);
  }
  const maskedBody = maskSql(sql);
  const lead = maskedBody.length - maskedBody.trimStart().length;
  const head = maskedBody.slice(lead);
  const first = /^[a-z]+/i.exec(head)?.[0]?.toLowerCase() ?? "";
  if (!KEYWORDS.has(first)) throw new Error("Only queries (SELECT, WITH, VALUES) and CREATE TABLE/VIEW ... AS are allowed.");
  if (first !== "create") return { kind: "read", sql: sql.trim() };
  const match = /^create\s+(table|view)\s+(?:if\s+not\s+exists\s+)?("[^"]*"|[a-z_][a-z0-9_]*)\s+as\s+(select|with|values)\b/id.exec(head);
  if (!match?.indices?.[2]) throw new Error("Only CREATE TABLE name AS SELECT ... and CREATE VIEW name AS SELECT ... write to the database.");
  const [from, to] = match.indices[2];
  const raw = sql.slice(lead + from, lead + to).replace(/^"|"$/g, "").replace(/""/g, '"');
  if (raw.toLowerCase() !== tableName(raw)) throw new Error("Name new tables and views with lowercase letters, digits and underscores.");
  return { kind: "create", sql: sql.trim(), object: match[1]!.toLowerCase() as "table" | "view", name: tableName(raw) };
}

/** A query's answer: column names, rows as arrays of plain values, and whether rows were left out. */
export interface QueryResult { columns: string[]; rows: unknown[][]; truncated: boolean }

/** The worker's body: one connection, one statement, bounded rows. Blobs come back as a size. */
const WORKER_SOURCE = `
const { parentPort, workerData } = require("node:worker_threads");
const { DatabaseSync } = require("node:sqlite");
const { path, sql, mode, rowCap } = workerData;
let db;
try {
  db = new DatabaseSync(path, { readOnly: mode === "read" });
  if (mode === "create") { db.exec(sql); parentPort.postMessage({ columns: [], rows: [], truncated: false }); }
  else {
    const statement = db.prepare(sql);
    statement.setReturnArrays(true);
    const columns = statement.columns().map((column) => column.name);
    const rows = [];
    let truncated = false;
    for (const row of statement.iterate()) {
      if (rows.length >= rowCap) { truncated = true; break; }
      rows.push(row.map((value) => value instanceof Uint8Array ? "<" + value.byteLength + " bytes>" : typeof value === "bigint" ? value.toString() : value));
    }
    parentPort.postMessage({ columns, rows, truncated });
  }
} catch (error) {
  parentPort.postMessage({ error: String(error && error.message || error) });
} finally {
  try { db && db.close(); } catch {}
}
`;

/** Runs one statement in a worker, stopped after `timeoutMs`. */
export function runInWorker(path: string, sql: string, options: { mode: "read" | "create"; rowCap: number; timeoutMs?: number; signal?: AbortSignal }): Promise<QueryResult> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(WORKER_SOURCE, { eval: true, workerData: { path, sql, mode: options.mode, rowCap: options.rowCap }, stderr: true });
    // The worker's experimental-feature warning is not the user's business.
    worker.stderr.resume();
    let done = false;
    const finish = (work: () => void) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      options.signal?.removeEventListener("abort", aborted);
      void worker.terminate();
      work();
    };
    const timeoutMs = options.timeoutMs ?? QUERY_TIMEOUT_MS;
    const timer = setTimeout(() => finish(() => reject(new Error(`The query took longer than ${Math.round(timeoutMs / 1000)} seconds and was stopped.`))), timeoutMs);
    const aborted = () => finish(() => reject(new Error("The query was cancelled.")));
    options.signal?.addEventListener("abort", aborted, { once: true });
    worker.once("message", (message: QueryResult & { error?: string }) => finish(() => {
      if (message.error) reject(new Error(cleanError(message.error)));
      else resolve(message);
    }));
    worker.once("error", (error) => finish(() => reject(new Error(cleanError(error.message)))));
    worker.once("exit", (code) => finish(() => reject(new Error(`The query stopped unexpectedly (${code}).`))));
  });
}

/** SQLite's message without its prefixes; a write on the read-only connection says why. */
export function cleanError(message: string): string {
  if (/readonly database/i.test(message)) return "Only queries (SELECT, WITH, VALUES) and CREATE TABLE/VIEW ... AS are allowed.";
  return message.replace(/^Error:\s*/, "").slice(0, 300);
}
