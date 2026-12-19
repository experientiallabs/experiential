import { useEffect, useState, type ReactNode } from "react";
import { ChevronRight } from "lucide-react";
import type { CrewBotChange, CrewPromptSection, SkillSummary } from "../../../shared.js";
import { readAdvanced } from "../../components/SettingsDialog.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { useSaver } from "./controls.js";
import { byteLength, firstLines, formatCount, reachLines, relativeTime, setupSteps, tokenEstimate, wontLines } from "./overview-lines.js";
import type { SettingsSectionId } from "./sections.js";
import { useT } from "../locales/use-locale.js";

/** Reads a host value for a bot, again whenever `key` changes; `undefined` while loading, `null` on failure. */
function useHost<T>(read: () => Promise<T>, key: unknown): T | null | undefined {
  const [value, setValue] = useState<T | null | undefined>(undefined);
  useEffect(() => {
    let live = true;
    read().then((next) => { if (live) setValue(next); }, () => { if (live) setValue(null); });
    return () => { live = false; };
  }, [key]); // `read` is a fresh closure each render; `key` decides when to read again.
  return value;
}

function List({ title, empty, lines }: { title: string; empty: string; lines: ReactNode[] }) {
  return <div className="crew-overview-list">
    <h3>{title}</h3>
    {lines.length ? <ul>{lines.map((line, index) => <li key={index}>{line}</li>)}</ul> : <p className="crew-settings-muted">{empty}</p>}
  </div>;
}

function PromptPreview({ sections }: { sections: CrewPromptSection[] | null | undefined }) {
  const t = useT();
  if (sections === undefined) return <p className="crew-settings-muted">{t("shellui.overview.previewLoading")}</p>;
  if (sections === null) return <p className="crew-settings-error">{t("shellui.overview.previewFailed")}</p>;
  const bytes = sections.reduce((total, section) => total + byteLength(section.text), 0);
  return <details className="crew-overview-preview">
    <summary>{t("shellui.overview.previewSummary", { bytes: formatCount(bytes), tokens: formatCount(tokenEstimate(bytes)) })}</summary>
    {sections.map((section, index) => <details key={`${index}-${section.label}`} className="crew-overview-prompt">
      <summary><span>{section.label}</span><span className="crew-settings-muted">{t("shellui.overview.bytes", { bytes: formatCount(byteLength(section.text)) })}</span></summary>
      <pre tabIndex={0}>{section.text}</pre>
    </details>)}
  </details>;
}

function RecentChanges({ changes }: { changes: CrewBotChange[] | null | undefined }) {
  const t = useT();
  const [all, setAll] = useState(false);
  const list = changes ?? [];
  const shown = all ? list : list.slice(0, 3);
  return <div className="crew-overview-list">
    <div className="crew-overview-heading">
      <h3>{t("shellui.settings.row.recentChanges")}</h3>
      {list.length > 3 && <button type="button" className="crew-settings-link" aria-expanded={all} onClick={() => setAll(!all)}>{all ? t("shellui.overview.showFewer") : t("shellui.overview.viewAll")}</button>}
    </div>
    {changes === null ? <p className="crew-settings-error">{t("shellui.overview.changesFailed")}</p>
      : shown.length ? <ul>{shown.map((change) => <li key={change.id} className="crew-overview-change">
        <span className="min-w-0 truncate" title={change.summary}>{change.summary}</span>
        <span className="crew-settings-muted"> · {relativeTime(change.at)}</span>
      </li>)}</ul>
        : <p className="crew-settings-muted">{changes === undefined ? t("shellui.common.loading") : t("shellui.overview.noChanges")}</p>}
  </div>;
}

/** A read-only summary of the bot: who it is, what to set up next, and what it does and reaches. */
export function OverviewSection({ open, close }: { open(section: SettingsSectionId): void; close(): void }) {
  const t = useT();
  const { bot } = useSaver();
  const { state } = useCrewView();
  const shell = useCrewShell();
  const crew = window.desktop.crew;
  const skills = useHost<SkillSummary[]>(() => window.desktop.skills(bot.conversationId), bot.conversationId);
  const connectors = useHost(() => window.desktop.connectors(), bot.conversationId);
  const preview = useHost(() => crew.promptPreview(bot.id), bot);
  // The prompt's size in bytes and tokens is technical detail: Advanced mode shows it.
  const [advanced] = useState(readAdvanced);
  const history = useHost(() => crew.botHistory(bot.id), bot);
  const selections = state.conversations.find((conversation) => conversation.id === bot.conversationId)?.connectors ?? [];
  const apps = selections.map((selection) => connectors?.find((entry) => entry.id === selection.id)?.name ?? selection.id);
  const browser = state.browserChats.includes(bot.conversationId);
  const steps = setupSteps(bot, apps.length);
  const status = shell.status({ kind: "bot", id: bot.id });
  const idle = !status.working && !status.queued && !status.paused && !status.archived && status.waiting === 0;
  const excerpt = firstLines(bot.personality);
  const does = [
    ...(skills ?? []).filter((skill) => skill.scope !== "builtin").map((skill) => skill.name),
    ...(bot.settings.checkWork.enabled ? [t("shellui.overview.checks")] : []),
  ];

  function setUp() {
    close();
    void shell.run(() => crew.send({ kind: "bot", id: bot.id }, t("shellui.overview.setupMessage")));
  }

  return <div className="crew-overview">
    {/* Name and role are the Identity rows just below; the overview starts at what the bot is told. */}
    <div className="crew-overview-who">
      {excerpt.text
        ? <p className="crew-overview-excerpt">{excerpt.text}</p>
        : <p className="crew-settings-muted">{t("crew.profile.noPersonality")}</p>}
      <button type="button" className="crew-settings-link" onClick={() => open("instructions")}>{excerpt.text ? t("shellui.overview.readAll") : t("shellui.overview.writeThem")}</button>
    </div>
    {(steps.length > 0 || idle) && <div role="region" aria-label={t("shellui.settings.row.setupIdeas")} className="crew-overview-setup">
      <h3>{t("shellui.settings.row.setupIdeas")}</h3>
      {steps.length > 0 && <ul>
        {steps.map((step) => <li key={step.label}>
          <button type="button" className="crew-overview-step"
            onClick={() => open(step.target)}><span>{step.label}</span><ChevronRight size={14} aria-hidden="true" /></button>
        </li>)}
      </ul>}
      {idle && <div className="crew-overview-setup-action">
        <button type="button" className="crew-overview-step" title={t("shellui.overview.setupHint")} onClick={setUp}><span>{t("shellui.settings.row.setUpWithTheBot")}</span><ChevronRight size={14} aria-hidden="true" /></button>
      </div>}
    </div>}
    <List title={t("shellui.settings.row.does")} empty={t("shellui.overview.doesEmpty")} lines={does} />
    <List title={t("shellui.settings.row.canReach")} empty={t("shellui.overview.reachEmpty")} lines={reachLines(bot, apps, browser)} />
    <List title={t("shellui.settings.row.wont")} empty={t("shellui.overview.wontEmpty")} lines={wontLines(bot, apps.length)} />
    {advanced && <PromptPreview sections={preview} />}
    <RecentChanges changes={history} />
  </div>;
}
