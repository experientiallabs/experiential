import { useEffect, useId, useRef, useState } from "react";
import { MAX_THREAD_LIMIT, type CrewSettings } from "../../../shared.js";
import { BotApprovalSettings } from "../chat/cards/index.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { ChiefRow } from "./CheckAndChief.js";
import { hostMessage, Row, SectionError, useDraft, useSaver } from "./controls.js";
import { useT } from "../locales/use-locale.js";

export function PermissionsSection({ chiefId, chiefChanged }: { chiefId: string | null | undefined; chiefChanged(): Promise<void> }) {
  const { bot } = useSaver();
  return <>
    {/* The same control and value as the chip under the message box. */}
    <BotApprovalSettings conversationId={bot.conversationId} botName={bot.name} />
    <ChiefRow chiefId={chiefId} changed={chiefChanged} />
    <SectionError section="permissions" />
  </>;
}

export function FolderSection() {
  const t = useT();
  const { bot, patch } = useSaver();
  const id = useId();
  const folder = bot.settings.folder;
  async function chooseProject() {
    const opened = await window.desktop.chooseWorkspace();
    if (opened) await patch("folder", { settings: { folder: { kind: "project", path: opened.workspace } } });
  }
  return <>
    <fieldset className="crew-settings-choices">
      <legend>{t("shellui.settings.row.folderForNewThreads")}</legend>
      <label>
        <input type="radio" name={`${id}-folder`} checked={folder.kind === "private"} onChange={() => void patch("folder", { settings: { folder: { kind: "private" } } })} />
        <span>{t("shellui.folder.private")}</span>
      </label>
      <label>
        <input type="radio" name={`${id}-folder`} checked={folder.kind === "project"} onChange={() => void chooseProject()} />
        <span className="min-w-0">{t("shellui.folder.project")}
          {folder.kind === "project" && <span className="crew-settings-path" title={folder.path}>{folder.path}</span>}
        </span>
      </label>
    </fieldset>
    {folder.kind === "project" && <button type="button" className="button crew-settings-small" onClick={() => void chooseProject()}>{t("shellui.folder.chooseAnother")}</button>}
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
  const t = useT();
  const { bot, patch } = useSaver();
  const id = useId();
  return <>
    <Row label={t("shellui.settings.row.parallelThreads")} htmlFor={`${id}-limit`} hint={t("shellui.limits.hint", { name: bot.name })}>
      <select id={`${id}-limit`} value={bot.settings.threadLimit ?? ""}
        onChange={(event) => void patch("limits", { settings: { threadLimit: event.target.value ? Number(event.target.value) : null } })}>
        <option value="">{defaultLimit ? t("shellui.settings.summary.defaultLimit", { count: defaultLimit }) : t("shellui.settings.summary.default")}</option>
        {Array.from({ length: MAX_THREAD_LIMIT }, (_, index) => index + 1).map((count) => <option key={count} value={count}>{count}</option>)}
      </select>
    </Row>
    <SectionError section="limits" />
  </>;
}

export function EveryBotSection({ settings, saved }: { settings: CrewSettings | null; saved(settings: CrewSettings): void }) {
  const t = useT();
  const { save } = useSaver();
  const id = useId();
  const rules = useDraft(settings?.rules ?? "", (text) => void save("every-bot", async () => saved(await window.desktop.crew.saveSettings({ rules: text }))));
  return <>
    <Row label={t("shellui.settings.row.rulesForEveryBot")} hint={t("shellui.rules.hint")} htmlFor={`${id}-rules`} stack>
      <textarea id={`${id}-rules`} value={rules.draft} rows={5} disabled={!settings} placeholder={t("shellui.rules.placeholder")}
        onChange={(event) => rules.change(event.target.value)} onBlur={rules.flush} />
    </Row>
    <SectionError section="every-bot" />
  </>;
}

export function ManageSection({ close }: { close(): void }) {
  const t = useT();
  const { bot } = useSaver();
  const shell = useCrewShell();
  const view = useCrewView();
  const crew = window.desktop.crew;
  const chat = { kind: "bot" as const, id: bot.id };
  const actions = [
    { label: bot.paused ? t("shellui.manage.resume") : t("shellui.settings.row.pause"), run: () => void shell.run(() => crew.setFlags(chat, { paused: !bot.paused })) },
    { label: bot.hidden ? t("crew.sidebar.show") : t("crew.sidebar.hide"), run: () => void shell.run(() => crew.setFlags(chat, { hidden: !bot.hidden })) },
    { label: t("crew.sidebar.duplicate"), run: () => void shell.run(async () => view.select({ kind: "bot", id: (await crew.duplicateBot(bot.id)).id })) },
    {
      label: t("shellui.settings.row.archive"), run: () => void shell.run(async () => {
        await crew.archiveBot(bot.id, true);
        close();
        shell.toast(t("shellui.manage.archived", { name: bot.name }), () => crew.archiveBot(bot.id, false));
      }),
    },
  ];
  return <div className="crew-settings-actions">
    {bot.paused && <p className="crew-settings-note">{t("shellui.manage.pausedNote", { name: bot.name })}</p>}
    {actions.map((action) => <button key={action.label} type="button" className="crew-settings-action" onClick={action.run}>{action.label}</button>)}
    <button type="button" className="crew-settings-action" data-danger="" onClick={() => { close(); shell.removeBot(bot); }}>{t("shellui.settings.row.delete")}</button>
  </div>;
}
