import { useEffect, useId, useRef, useState } from "react";
import { MAX_THREAD_LIMIT, type CrewApprovalMode, type CrewSettings } from "../../../shared.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { ChiefRow } from "./CheckAndChief.js";
import { hostMessage, Row, SectionError, useDraft, useSaver } from "./controls.js";

const approvals: { value: CrewApprovalMode; label: string }[] = [
  { value: "ask", label: "Ask before a tool's first use in each conversation" },
  { value: "allow", label: "Run every tool without asking" },
];

export function PermissionsSection({ chiefId, chiefChanged }: { chiefId: string | null | undefined; chiefChanged(): Promise<void> }) {
  const { bot, patch } = useSaver();
  const id = useId();
  return <>
    <fieldset className="crew-settings-choices">
      <legend>Tool approval</legend>
      {approvals.map((option) => <label key={option.value}>
        <input type="radio" name={`${id}-approval`} value={option.value} checked={bot.settings.approval === option.value}
          onChange={() => void patch("permissions", { settings: { approval: option.value } })} />
        <span>{option.label}</span>
      </label>)}
    </fieldset>
    <ChiefRow chiefId={chiefId} changed={chiefChanged} />
    <SectionError section="permissions" />
  </>;
}

export function FolderSection() {
  const { bot, patch } = useSaver();
  const id = useId();
  const folder = bot.settings.folder;
  async function chooseProject() {
    const opened = await window.desktop.chooseWorkspace();
    if (opened) await patch("folder", { settings: { folder: { kind: "project", path: opened.workspace } } });
  }
  return <>
    <fieldset className="crew-settings-choices">
      <legend>Folder for new threads</legend>
      <label>
        <input type="radio" name={`${id}-folder`} checked={folder.kind === "private"} onChange={() => void patch("folder", { settings: { folder: { kind: "private" } } })} />
        <span>Private folder</span>
      </label>
      <label>
        <input type="radio" name={`${id}-folder`} checked={folder.kind === "project"} onChange={() => void chooseProject()} />
        <span className="min-w-0">Project folder
          {folder.kind === "project" && <span className="crew-settings-path" title={folder.path}>{folder.path}</span>}
        </span>
      </label>
    </fieldset>
    {folder.kind === "project" && <button type="button" className="button crew-settings-small" onClick={() => void chooseProject()}>Choose another folder</button>}
    <SectionError section="folder" />
  </>;
}

/** The app-wide Crew settings (default thread limit and rules), read once per panel. */
export function useCrewSettings(): [CrewSettings | null, (settings: CrewSettings) => void] {
  const [settings, setSettings] = useState<CrewSettings | null>(null);
  const view = useCrewView();
  const report = useRef(view.report);
  report.current = view.report;
  useEffect(() => {
    let live = true;
    window.desktop.crew.settings().then((value) => { if (live) setSettings(value); }, (error) => report.current(hostMessage(error)));
    return () => { live = false; };
  }, []);
  return [settings, setSettings];
}

export function LimitsSection({ defaultLimit }: { defaultLimit: number | null }) {
  const { bot, patch } = useSaver();
  const id = useId();
  return <>
    <Row label="Parallel threads" htmlFor={`${id}-limit`} hint={`How many of ${bot.name}'s threads run at once. Extra messages wait for a free slot.`}>
      <select id={`${id}-limit`} value={bot.settings.threadLimit ?? ""}
        onChange={(event) => void patch("limits", { settings: { threadLimit: event.target.value ? Number(event.target.value) : null } })}>
        <option value="">Default{defaultLimit ? ` (${defaultLimit})` : ""}</option>
        {Array.from({ length: MAX_THREAD_LIMIT }, (_, index) => index + 1).map((count) => <option key={count} value={count}>{count}</option>)}
      </select>
    </Row>
    <SectionError section="limits" />
  </>;
}

export function EveryBotSection({ settings, saved }: { settings: CrewSettings | null; saved(settings: CrewSettings): void }) {
  const { save } = useSaver();
  const id = useId();
  const rules = useDraft(settings?.rules ?? "", (text) => void save("every-bot", async () => saved(await window.desktop.crew.saveSettings({ rules: text }))));
  return <>
    <Row label="Rules for every bot" hint="Shared by all bots, read beside each one's own instructions." htmlFor={`${id}-rules`} stack>
      <textarea id={`${id}-rules`} value={rules.draft} rows={5} disabled={!settings} placeholder="Answer in English. Never send email without asking."
        onChange={(event) => rules.change(event.target.value)} onBlur={rules.flush} />
    </Row>
    <SectionError section="every-bot" />
  </>;
}

export function ManageSection({ close }: { close(): void }) {
  const { bot } = useSaver();
  const shell = useCrewShell();
  const view = useCrewView();
  const crew = window.desktop.crew;
  const chat = { kind: "bot" as const, id: bot.id };
  const actions = [
    { label: bot.paused ? "Resume" : "Pause", run: () => void shell.run(() => crew.setFlags(chat, { paused: !bot.paused })) },
    { label: bot.hidden ? "Show in sidebar" : "Hide from sidebar", run: () => void shell.run(() => crew.setFlags(chat, { hidden: !bot.hidden })) },
    { label: "Duplicate", run: () => void shell.run(async () => view.select({ kind: "bot", id: (await crew.duplicateBot(bot.id)).id })) },
    {
      label: "Archive", run: () => void shell.run(async () => {
        await crew.archiveBot(bot.id, true);
        close();
        shell.toast(`${bot.name} archived`, () => crew.archiveBot(bot.id, false));
      }),
    },
  ];
  return <div className="crew-settings-actions">
    {bot.paused && <p className="crew-settings-note">{bot.name} is paused. New messages wait until you resume.</p>}
    {actions.map((action) => <button key={action.label} type="button" className="crew-settings-action" onClick={action.run}>{action.label}</button>)}
    <button type="button" className="crew-settings-action" data-danger="" onClick={() => { close(); shell.removeBot(bot); }}>Delete</button>
  </div>;
}
