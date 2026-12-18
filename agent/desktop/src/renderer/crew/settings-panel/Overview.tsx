import { useEffect, useState, type ReactNode } from "react";
import type { CrewBotChange, CrewPromptSection, SkillSummary } from "../../../shared.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { useSaver } from "./controls.js";
import { byteLength, firstLines, formatCount, reachLines, relativeTime, setupSteps, tokenEstimate, wontLines } from "./overview-lines.js";
import type { SettingsSectionId } from "./sections.js";

const SETUP_MESSAGE = "Help me set you up. Ask me a few short questions about what I need from you, then suggest your role, standing instructions and working folder.";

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
  if (sections === undefined) return <p className="crew-settings-muted">Loading the prompt preview...</p>;
  if (sections === null) return <p className="crew-settings-error">Couldn't load the prompt preview.</p>;
  const bytes = sections.reduce((total, section) => total + byteLength(section.text), 0);
  return <details className="crew-overview-preview">
    <summary>Prompt preview · {formatCount(bytes)} bytes ≈ {formatCount(tokenEstimate(bytes))} tokens</summary>
    {sections.map((section, index) => <details key={`${index}-${section.label}`} className="crew-overview-prompt">
      <summary><span>{section.label}</span><span className="crew-settings-muted">{formatCount(byteLength(section.text))} bytes</span></summary>
      <pre tabIndex={0}>{section.text}</pre>
    </details>)}
  </details>;
}

function RecentChanges({ changes }: { changes: CrewBotChange[] | null | undefined }) {
  const [all, setAll] = useState(false);
  const list = changes ?? [];
  const shown = all ? list : list.slice(0, 3);
  return <div className="crew-overview-list">
    <div className="crew-overview-heading">
      <h3>Recent changes</h3>
      {list.length > 3 && <button type="button" className="crew-settings-link" aria-expanded={all} onClick={() => setAll(!all)}>{all ? "Show fewer" : "View all"}</button>}
    </div>
    {changes === null ? <p className="crew-settings-error">Couldn't load the changes.</p>
      : shown.length ? <ul>{shown.map((change) => <li key={change.id} className="crew-overview-change">
        <span className="min-w-0 truncate" title={change.summary}>{change.summary}</span>
        <span className="crew-settings-muted"> · {relativeTime(change.at)}</span>
      </li>)}</ul>
        : <p className="crew-settings-muted">{changes === undefined ? "Loading..." : "Nothing changed recently."}</p>}
  </div>;
}

/** A read-only summary of the bot: who it is, what to set up next, and what it does and reaches. */
export function OverviewSection({ open, close }: { open(section: SettingsSectionId): void; close(): void }) {
  const { bot } = useSaver();
  const { state } = useCrewView();
  const shell = useCrewShell();
  const crew = window.desktop.crew;
  const skills = useHost<SkillSummary[]>(() => window.desktop.skills(bot.conversationId), bot.conversationId);
  const connectors = useHost(() => window.desktop.connectors(), bot.conversationId);
  const preview = useHost(() => crew.promptPreview(bot.id), bot);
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
    ...(bot.settings.checkWork.enabled ? ["Checks its answers before they count"] : []),
  ];

  function setUp() {
    close();
    void shell.run(() => crew.send({ kind: "bot", id: bot.id }, SETUP_MESSAGE));
  }

  return <div className="crew-overview">
    <div className="crew-overview-who">
      <strong>{bot.name}</strong>
      {bot.role.trim() && <span className="crew-settings-muted">{bot.role}</span>}
      {excerpt.text
        ? <p className="crew-overview-excerpt">{excerpt.text}</p>
        : <p className="crew-settings-muted">No standing instructions yet.</p>}
      <button type="button" className="crew-settings-link" onClick={() => open("instructions")}>{excerpt.text ? "Read all" : "Write them"}</button>
    </div>
    {(steps.length > 0 || idle) && <div role="region" aria-label="Setup ideas" className="crew-overview-setup">
      <h3>Setup ideas</h3>
      {steps.length > 0 && <ul>
        {steps.map((step) => <li key={step.label}>
          <button type="button" className="crew-settings-link"
            onClick={() => step.target === "library" ? shell.openPanel("library") : open(step.target)}>{step.label}</button>
        </li>)}
      </ul>}
      {idle && <div className="crew-overview-setup-action">
        <button type="button" className="button crew-settings-small" onClick={setUp}>Set up with the bot</button>
        <span className="crew-settings-muted">It asks a few questions and helps you set up.</span>
      </div>}
    </div>}
    <List title="Does" empty="Nothing scheduled or learned yet." lines={does} />
    <List title="Can reach" empty="Nothing yet." lines={reachLines(bot, apps, browser)} />
    <List title="Won't" empty="Nothing listed." lines={wontLines(bot, apps.length)} />
    <PromptPreview sections={preview} />
    <RecentChanges changes={history} />
  </div>;
}
