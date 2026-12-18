import { useCallback, useEffect, useState } from "react";
import type { DataApi } from "../../../../main/crew-features/data.js";
import type { DataView } from "../../../../main/crew-features/data-tools.js";
import type { QueryResult } from "../../../../main/crew-features/data-sql.js";
import type { TableInfo } from "../../../../main/crew-features/data-store.js";
import type { CrewChat } from "../../../../shared.js";
import type { ToolView } from "../../../events.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { DataChart } from "./DataChart.js";
import { DataTable } from "./DataTable.js";

const api = crewFeature<DataApi>("data");
const message = (error: unknown) => (error instanceof Error ? error.message : String(error)).replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** What `data_show` put in the chat: a chart or a table, read back from the host by its view id. */
export function DataShowCard({ tool, view }: { tool: ToolView; view: CrewView }) {
  const id = Number(/^Shown view (\d+):/.exec(tool.output)?.[1] ?? NaN);
  const [shown, setShown] = useState<DataView | null>(null);
  useEffect(() => {
    if (!tool.done || tool.error || !Number.isInteger(id) || !view.conversationId) return;
    let live = true;
    void api.view(view.conversationId, id).then((next) => { if (live) setShown(next); }, () => {});
    return () => { live = false; };
  }, [tool.done, tool.error, id, view.conversationId]);
  if (tool.error) return <section className="data-card" aria-label="Data"><p className="data-meta">Could not show the data: {tool.output}</p></section>;
  if (!tool.done) return <section className="data-card" aria-label="Data"><p className="data-meta">Running the query...</p></section>;
  if (!shown) return null;
  return <section className="data-card" aria-label={shown.title}>
    <header><strong>{shown.title}</strong><span className="data-meta">{shown.kind === "chart" ? `${shown.rows.length} points` : `${shown.rows.length} rows${shown.truncated ? ", more not shown" : ""}`}</span></header>
    {shown.kind === "chart" && shown.chart ? <DataChart chart={shown.chart} rows={shown.rows} title={shown.title} /> : <DataTable columns={shown.columns} rows={shown.rows} label={shown.title} />}
  </section>;
}

/** The Data tab: the chat's tables with row counts; one opens to its first rows. */
export function DataTab({ chat }: { chat: CrewChat }) {
  const [tables, setTables] = useState<TableInfo[] | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [preview, setPreview] = useState<QueryResult | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const load = useCallback(() => { void api.tables(chat).then(setTables, (error) => setProblem(message(error))); }, [chat]);
  useEffect(load, [load]);
  useEffect(() => {
    setPreview(null);
    if (!open) return;
    let live = true;
    void api.preview(chat, open).then((next) => { if (live) setPreview(next); }, (error) => setProblem(message(error)));
    return () => { live = false; };
  }, [chat, open]);
  if (!tables) return <p className="data-meta">{problem ?? "Loading..."}</p>;
  const current = tables.find((table) => table.name === open);
  return <div className="data-tab" aria-label="Data">
    {problem && <p role="alert" className="data-problem">{problem}</p>}
    {!tables.length && <p className="data-meta">No tables yet. Ask the bot to load a CSV, JSON, Excel or SQLite file.</p>}
    {current ? <div className="data-tab-open">
      <div className="data-tab-bar">
        <button type="button" className="button" onClick={() => setOpen(null)}>All tables</button>
        <span className="ml-auto" />
        <button type="button" className="button" onClick={() => void api.remove(chat, current.name).then((removed) => { if (removed) { setOpen(null); load(); } }, (error) => setProblem(message(error)))}>Delete</button>
      </div>
      <p className="data-tab-name"><strong>{current.name}</strong><span className="data-meta">{current.kind}{current.rows === null ? "" : ` · ${current.rows.toLocaleString("en-US")} rows`}</span></p>
      {preview ? <DataTable columns={preview.columns} rows={preview.rows} label={`${current.name} preview`} /> : <p className="data-meta">Loading...</p>}
    </div>
      : <ul className="data-tab-list">{tables.map((table) => <li key={table.name}>
        <button type="button" className="data-tab-row" onClick={() => setOpen(table.name)}>
          <strong>{table.name}</strong>
          <span>{[table.kind === "table" ? null : table.kind, table.rows === null ? null : `${table.rows.toLocaleString("en-US")} rows`, `${table.columns.length} columns`].filter(Boolean).join(" · ")}</span>
        </button>
      </li>)}</ul>}
  </div>;
}

messageRenderers.register(toolRenderer({ id: "data-show", tool: "data_show", render: ({ tool, view }) => <DataShowCard tool={tool} view={view} /> }));
profileTabs.register({ id: "data", label: "Data", appliesTo: ["bot", "channel"], render: ({ chat }) => <DataTab key={`${chat.kind}-${chat.id}`} chat={chat} /> });
