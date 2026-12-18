import { chmod, mkdir } from "node:fs/promises";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { CrewChat } from "../../shared.js";
import type { Dataset } from "./data-load.js";
import { quote, runInWorker, tableName, type QueryResult } from "./data-sql.js";

/**
 * One SQLite database per bot and per channel (`<data dir>/<kind>-<id>.sqlite`, owner-only). Loads
 * and saved results are written here on the app's side; a bot's own SQL only ever runs in the
 * bounded worker (`data-sql.ts`).
 */

export const RESULT_ROWS = 10_000;
export const PREVIEW_ROWS = 50;
const META = "_crew_results";

export interface TableInfo { name: string; kind: "table" | "view" | "result"; rows: number | null; columns: { name: string; type: string }[] }
export interface ResultInfo { name: string; sql: string; rows: number; truncated: boolean; created: string }

export function databaseFile(dataDir: string, chat: CrewChat): string {
  if (!/^[a-z0-9-]{1,64}$/.test(chat.id)) throw new Error("Unknown chat.");
  return join(dataDir, `${chat.kind}-${chat.id}.sqlite`);
}

/** The database of one chat. Opened per call: node:sqlite connections are cheap, and nothing stays locked. */
export class ChatDatabase {
  constructor(readonly path: string) {}

  /** Opens the writable connection, creating the file owner-only. */
  async open(): Promise<DatabaseSync> {
    await mkdir(join(this.path, ".."), { recursive: true, mode: 0o700 });
    const db = new DatabaseSync(this.path);
    await chmod(this.path, 0o600).catch(() => {});
    db.exec(`PRAGMA journal_mode = WAL; CREATE TABLE IF NOT EXISTS ${META} (name TEXT PRIMARY KEY, sql TEXT NOT NULL, rows INTEGER NOT NULL, truncated INTEGER NOT NULL, created TEXT NOT NULL)`);
    return db;
  }

  private async with<T>(work: (db: DatabaseSync) => T): Promise<T> {
    const db = await this.open();
    try { return work(db); } finally { db.close(); }
  }

  exists(name: string): Promise<boolean> {
    return this.with((db) => Boolean(db.prepare("SELECT 1 FROM sqlite_master WHERE name = ? AND type IN ('table','view')").get(name)));
  }

  /** Writes a dataset as a table. Refuses to overwrite unless `replace`. */
  write(name: string, data: Dataset, replace: boolean): Promise<number> {
    return this.with((db) => {
      const existing = db.prepare("SELECT type FROM sqlite_master WHERE name = ?").get(name) as { type?: string } | undefined;
      if (existing && !replace) throw new Error(`A table named ${name} exists. Pass replace: true to load over it.`);
      db.exec("BEGIN");
      try {
        if (existing) db.exec(`DROP ${existing.type === "view" ? "VIEW" : "TABLE"} ${quote(name)}`);
        db.prepare(`DELETE FROM ${META} WHERE name = ?`).run(name);
        db.exec(`CREATE TABLE ${quote(name)} (${data.columns.map((column, index) => `${quote(column)} ${data.types[index]}`).join(", ")})`);
        const insert = db.prepare(`INSERT INTO ${quote(name)} VALUES (${data.columns.map(() => "?").join(", ")})`);
        for (const row of data.rows) insert.run(...row);
        db.exec("COMMIT");
      } catch (error) {
        db.exec("ROLLBACK");
        throw error;
      }
      return data.rows.length;
    });
  }

  /** Saves a query's rows as `chosen`, or the next `result_<n>`, and remembers its SQL. */
  saveResult(sql: string, result: QueryResult, chosen?: string): Promise<ResultInfo> {
    return this.with((db) => {
      const last = db.prepare(`SELECT max(CAST(substr(name, 8) AS INTEGER)) AS n FROM ${META} WHERE name GLOB 'result_[0-9]*'`).get() as { n: number | null };
      const name = chosen ?? `result_${(last.n ?? 0) + 1}`;
      const columns = result.columns.map((column, index) => column || `column_${index + 1}`);
      const unique = columns.map((column, index) => columns.indexOf(column) === index ? column : `${column}_${index + 1}`);
      db.exec("BEGIN");
      try {
        db.exec(`CREATE TABLE ${quote(name)} (${unique.map((column) => quote(column)).join(", ")})`);
        const insert = db.prepare(`INSERT INTO ${quote(name)} VALUES (${unique.map(() => "?").join(", ")})`);
        for (const row of result.rows) insert.run(...(row as (string | number | null)[]));
        const info: ResultInfo = { name, sql, rows: result.rows.length, truncated: result.truncated, created: new Date().toISOString() };
        db.prepare(`INSERT INTO ${META} VALUES (?, ?, ?, ?, ?)`).run(name, sql, info.rows, info.truncated ? 1 : 0, info.created);
        db.exec("COMMIT");
        return info;
      } catch (error) {
        db.exec("ROLLBACK");
        throw error;
      }
    });
  }

  /** Tables, views and saved results, with their columns and row counts (views are not counted). */
  tables(): Promise<TableInfo[]> {
    return this.with((db) => {
      const results = new Set((db.prepare(`SELECT name FROM ${META}`).all() as { name: string }[]).map((row) => row.name));
      const objects = db.prepare("SELECT name, type FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' AND name <> ? ORDER BY name").all(META) as { name: string; type: string }[];
      return objects.map(({ name, type }) => {
        const columns = (db.prepare(`PRAGMA table_info(${quote(name)})`).all() as { name: string; type: string }[]).map((column) => ({ name: column.name, type: column.type || "ANY" }));
        const rows = type === "table" ? (db.prepare(`SELECT count(*) AS n FROM ${quote(name)}`).get() as { n: number }).n : null;
        return { name, kind: type === "view" ? "view" : results.has(name) ? "result" : "table", rows, columns } satisfies TableInfo;
      });
    });
  }

  result(name: string): Promise<ResultInfo | null> {
    return this.with((db) => {
      const row = db.prepare(`SELECT * FROM ${META} WHERE name = ?`).get(name) as { name: string; sql: string; rows: number; truncated: number; created: string } | undefined;
      return row ? { ...row, truncated: Boolean(row.truncated) } : null;
    });
  }

  /** Drops a table, view or result. */
  remove(name: string): Promise<void> {
    return this.with((db) => {
      const existing = db.prepare("SELECT type FROM sqlite_master WHERE name = ?").get(name) as { type?: string } | undefined;
      if (!existing || name === META) throw new Error(`There is no table named ${name}.`);
      db.exec(`DROP ${existing.type === "view" ? "VIEW" : "TABLE"} ${quote(name)}`);
      db.prepare(`DELETE FROM ${META} WHERE name = ?`).run(name);
    });
  }

  /** A query on the read-only worker connection. */
  async query(sql: string, rowCap: number, signal?: AbortSignal): Promise<QueryResult> {
    await this.with(() => undefined); // Makes sure the file exists before a read-only open.
    return runInWorker(this.path, sql, { mode: "read", rowCap, signal });
  }

  /** `CREATE TABLE/VIEW ... AS` on the worker's writable connection. */
  async create(sql: string, signal?: AbortSignal): Promise<void> {
    await this.with(() => undefined);
    await runInWorker(this.path, sql, { mode: "create", rowCap: 0, signal });
  }

  /** The first rows of a table, view or result. */
  async preview(name: unknown, rows = PREVIEW_ROWS): Promise<QueryResult> {
    const table = tableName(name, "table");
    if (!await this.exists(table)) throw new Error(`There is no table named ${table}.`);
    return this.query(`SELECT * FROM ${quote(table)} LIMIT ${rows}`, rows);
  }
}
