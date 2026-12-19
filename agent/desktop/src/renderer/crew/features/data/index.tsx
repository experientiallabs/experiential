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
import { t, useT } from "../../locales/use-locale.js";
import { Button, EmptyState } from "../../../ui/index.js";
import { ChevronLeft } from "lucide-react";

const api = crewFeature<DataApi>("data");
const message = (error: unknown) => (error instanceof Error ? error.message : String(error)).replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** What `data_show` put in the chat: a chart or a table, read back from the host by its view id. */
export function DataShowCard({ tool, view }: { tool: ToolView; view: CrewView }) {
  const t = useT();
  const id = Number(/^Shown view (\d+):/.exec(tool.output)?.[1] ?? NaN);
  const [shown, setShown] = useState<DataView | null>(null);
  useEffect(() => {
    if (!tool.done || tool.error || !Number.isInteger(id) || !view.conversationId) return;
    let live = true;
    void api.view(view.conversationId, id).then((next) => { if (live) setShown(next); }, () => {});
    return () => { live = false; };
  }, [tool.done, tool.error, id, view.conversationId]);
  if (tool.error) return <section className="data-card" aria-label={t("sharing.data.tab")}><p className="data-meta">{t("sharing.data.failed", { problem: tool.output })}</p></section>;
  if (!tool.done) return <section className="data-card" aria-label={t("sharing.data.tab")}><p className="data-meta">{t("sharing.data.running")}</p></section>;
  if (!shown) return null;
  return <section className="data-card" aria-label={shown.title}>
    <header><strong>{shown.title}</strong><span className="data-meta">{shown.kind === "chart" ? t("sharing.data.points", { count: shown.rows.length }) : t(shown.truncated ? "sharing.data.rowsMore" : "sharing.data.rows", { count: shown.rows.length })}</span></header>
    {shown.kind === "chart" && shown.chart ? <DataChart chart={shown.chart} rows={shown.rows} title={shown.title} /> : <DataTable columns={shown.columns} rows={shown.rows} label={shown.title} />}
  </section>;
}

/** A table's kind in words: table, view or result. */
const kindText = (kind: TableInfo["kind"]) => t(`sharing.data.kind.${kind}`);

/** The Data tab: the chat's tables with row counts; one opens to its first rows. */
export function DataTab({ chat }: { chat: CrewChat }) {
  const t = useT();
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
  if (!tables) return <p className="data-meta">{problem ?? t("sharing.data.loading")}</p>;
  const current = tables.find((table) => table.name === open);
  return <div className="data-tab" aria-label={t("sharing.data.tab")}>
    {problem && <p role="alert" className="data-problem">{problem}</p>}
    {!tables.length && <EmptyState>{t("sharing.data.none")}</EmptyState>}
    {current ? <div className="data-tab-open">
      <div className="data-tab-bar">
        <Button size="sm" variant="ghost" className="data-back" icon={<ChevronLeft size={14} />} onClick={() => setOpen(null)}>{t("sharing.data.all")}</Button>
        <span className="ms-auto" />
        <Button size="sm" variant="ghost" className="data-delete" onClick={() => void api.remove(chat, current.name).then((removed) => { if (removed) { setOpen(null); load(); } }, (error) => setProblem(message(error)))}>{t("sharing.delete")}</Button>
      </div>
      <p className="data-tab-name"><strong>{current.name}</strong><span className="data-meta">{[kindText(current.kind), current.rows === null ? null : t("sharing.data.rows", { count: current.rows })].filter(Boolean).join(" · ")}</span></p>
      {preview ? <DataTable columns={preview.columns} rows={preview.rows} label={t("sharing.data.preview", { name: current.name })} /> : <p className="data-meta">{t("sharing.data.loading")}</p>}
    </div>
      : <ul className="data-tab-list">{tables.map((table) => <li key={table.name}>
        <button type="button" className="data-tab-row" onClick={() => setOpen(table.name)}>
          <strong>{table.name}</strong>
          <span>{[table.kind === "table" ? null : kindText(table.kind), table.rows === null ? null : t("sharing.data.rows", { count: table.rows }), t("sharing.data.columns", { count: table.columns.length })].filter(Boolean).join(" · ")}</span>
        </button>
      </li>)}</ul>}
  </div>;
}

messageRenderers.register(toolRenderer({ id: "data-show", tool: "data_show", render: ({ tool, view }) => <DataShowCard tool={tool} view={view} /> }));
profileTabs.register({ id: "data", order: 30, get label() { return t("sharing.data.tab"); }, appliesTo: ["bot", "channel"], place: "work", render: ({ chat }) => <DataTab key={`${chat.kind}-${chat.id}`} chat={chat} /> });
