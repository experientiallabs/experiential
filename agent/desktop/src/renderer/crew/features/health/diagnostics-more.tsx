import { useEffect, useState } from "react";
import type { BotCaches, Performance } from "../../../../main/crew-features/health.js";
import { decisionsCsv, type Decision } from "../../../../main/crew/decisions.js";
import { Button, EmptyState, Select, SettingsRow, SettingsSection } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { formatTime, problemOf } from "../shell/api.js";
import { decisionText, HEALTH, health, nameIn, sizeText } from "./api.js";

const ALL = "all";

/** What the app decided on its own (routing, pauses, caps, approvals), by bot, with a CSV export. */
function Decisions({ view }: { view: CrewView }) {
  const t = useT();
  const [entries, setEntries] = useState<Decision[]>([]);
  const [bot, setBot] = useState(ALL);
  const load = () => void health.decisions().then(setEntries, () => {});
  useEffect(load, []);
  useCrewFeatureEvent(HEALTH, "decisions", load);
  const shown = (bot === ALL ? entries : entries.filter((entry) => entry.botId === bot)).slice().reverse();
  const exportCsv = () => {
    const csv = decisionsCsv([...shown].reverse(), (id) => nameIn(view.roster, "bot", id), (entry) => decisionText(entry, view.roster));
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    link.download = "crew-decisions.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
  };
  return <SettingsSection title={t("health.decisions")}>
    <SettingsRow title={t("health.decisionsBot")}>
      <Select label={t("health.decisionsBot")} value={bot} onChange={setBot}
        options={[{ value: ALL, label: t("health.allBots") }, ...view.roster.bots.map((entry) => ({ value: entry.id, label: entry.name }))]} />
      <Button disabled={!shown.length} onClick={exportCsv}>{t("health.exportCsv")}</Button>
    </SettingsRow>
    {shown.length === 0 ? <EmptyState>{t("health.decisionsEmpty")}</EmptyState>
      : <ol className="crew-shell-log" aria-label={t("health.decisions")}>{shown.slice(0, 200).map((entry, index) => <li key={`${entry.at}-${index}`}>
        <time dateTime={new Date(entry.at).toISOString()}>{formatTime(entry.at)}</time><span className="crew-shell-log-source">{t(`health.kind.${entry.kind}`)}</span><span>{decisionText(entry, view.roster)}</span>
      </li>)}</ol>}
  </SettingsSection>;
}

/** How long the app took to start, each process (runners named by their bot) and a low-memory line. */
function PerformanceSection({ view }: { view: CrewView }) {
  const t = useT();
  const [data, setData] = useState<Performance | null>(null);
  const load = () => void health.performance().then(setData, () => {});
  useEffect(load, []);
  if (!data) return null;
  const label = (row: Performance["processes"][number]) => row.type === "runner"
    ? t("health.runnerOf", { name: row.chat ? nameIn(view.roster, row.chat.kind, row.chat.id) : t("health.gone") }) : t(`health.process.${["browser", "tab", "gpu", "utility"].includes(row.type) ? row.type : "other"}`);
  return <SettingsSection title={t("health.performance")}>
    <SettingsRow title={t("health.startedIn")}><span className="settings-value">{data.startedInMs === null ? "-" : t("health.seconds", { count: (data.startedInMs / 1000).toFixed(1) })}</span></SettingsRow>
    <SettingsRow title={t("health.memory")} description={data.memory.pressure ? <span role="alert">{t("health.pressure")}</span> : undefined}>
      <span className="settings-value">{t("health.memoryFree", { free: String(data.memory.freeMb), total: String(data.memory.totalMb) })}</span>
      <Button onClick={load}>{t("health.refresh")}</Button>
    </SettingsRow>
    <table className="crew-health-table" aria-label={t("health.processes")}>
      <thead><tr><th>{t("health.process")}</th><th>{t("health.pid")}</th><th>{t("health.memory")}</th><th>{t("health.cpu")}</th></tr></thead>
      <tbody>{data.processes.map((row) => <tr key={row.pid}><td>{label(row)}</td><td>{row.pid}</td><td>{sizeText(row.memoryKb * 1024)}</td><td>{row.cpu}%</td></tr>)}</tbody>
    </table>
  </SettingsSection>;
}

/** Each bot's caches with their size and a Clear, refused while that bot works. */
function Caches({ view }: { view: CrewView }) {
  const t = useT();
  const [caches, setCaches] = useState<BotCaches[] | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => { void health.caches().then(setCaches, () => {}); }, []);
  if (!caches) return null;
  const rows = caches.flatMap((entry) => entry.kinds.map((kind) => ({ botId: entry.botId, ...kind })));
  return <SettingsSection title={t("health.caches")}>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    {rows.length === 0 ? <EmptyState>{t("health.cachesEmpty")}</EmptyState> : rows.map((row) => {
      const name = nameIn(view.roster, "bot", row.botId);
      return <SettingsRow key={`${row.botId}:${row.id}`} title={`${name} · ${t(`caches.kind.${row.id}`)}`}>
        <span className="settings-value">{sizeText(row.bytes)}</span>
        <Button disabled={row.bytes === 0} aria-label={t("health.clearCache", { name, kind: t(`caches.kind.${row.id}`) })}
          onClick={() => { setProblem(""); void health.clearCache(row.botId, row.id).then(setCaches, (error) => setProblem(problemOf(error))); }}>{t("health.clear")}</Button>
      </SettingsRow>;
    })}
  </SettingsSection>;
}

/** Settings, Diagnostics (Advanced): decisions, performance and caches beside the log. */
export function DiagnosticsMore({ view }: { view: CrewView }) {
  return <><Decisions view={view} /><PerformanceSection view={view} /><Caches view={view} /></>;
}
