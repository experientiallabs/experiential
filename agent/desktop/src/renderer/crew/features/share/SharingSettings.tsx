import { useCallback, useEffect, useRef, useState } from "react";
import { Copy } from "lucide-react";
import type { ControlAccess, ControlInfo, ControlTokenView, ShareApi } from "../../../../main/crew-features/share.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { Button, IconButton, Select, SettingsRow, SettingsSection } from "../../../ui/index.js";
import { messageOf } from "./ShareDialog.js";
import { openShareFromSettings } from "./store.js";
import { t, useT } from "../../locales/use-locale.js";
import { technicalNow } from "../../discovery/gates.js";

const api = crewFeature<ShareApi>("share");

/** A code block with its copy button inside, top-end. */
export function CopyBlock({ label, copyLabel, text, collapsed = false }: { label: string; copyLabel: string; text: string; collapsed?: boolean }) {
  const t = useT();
  const [copied, setCopied] = useState(false);
  const copy = () => void window.desktop.copyText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); });
  // Setup text for scripts (a JSON block, a command with a data path) is copied, not read: one button, the text behind Details.
  if (collapsed) return <div className="share-copy">
    <Button size="sm" icon={<Copy size={14} />} onClick={copy}>{copied ? t("sharing.copied") : copyLabel}</Button>
    <details className="share-copy-details"><summary>{t("ui.details")}</summary><pre dir="ltr" aria-label={label}>{text}</pre></details>
  </div>;
  return <div className="share-code">
    <pre dir="ltr" aria-label={label}>{text}</pre>
    <IconButton size={24} label={copyLabel} title={copied ? t("sharing.copied") : t("sharing.copy")} icon={<Copy size={14} />} onClick={copy} />
  </div>;
}

const date = (at: number | null) => at === null ? t("sharing.settings.never") : new Date(at).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
const ORIGINS = new Set(["paired", "created", "serve", "bot"]);
const originText = (origin: string) => ORIGINS.has(origin) ? t(`sharing.settings.origin.${origin}`) : origin;

function KeyRow({ entry, onRevoke }: { entry: ControlTokenView; onRevoke(): void }) {
  const t = useT();
  const facts = { scope: t(entry.scope === "read" ? "sharing.settings.scope.read" : "sharing.settings.scope.control"), origin: originText(entry.origin), used: date(entry.lastUsedAt) };
  return <SettingsRow title={entry.name} description={entry.expiresAt !== null ? t("sharing.settings.keyLineEnds", { ...facts, ends: date(entry.expiresAt) }) : t("sharing.settings.keyLine", facts)}>
    <Button aria-label={t("sharing.settings.revokeNamed", { name: entry.name })} onClick={onRevoke}>{t("sharing.settings.revoke")}</Button>
  </SettingsRow>;
}

/** Keys of the control socket, bots allowed to use it, paused bots and channels. */
function ControlSection({ view, info }: { view: CrewView; info: ControlInfo | null }) {
  const t = useT();
  const [access, setAccess] = useState<ControlAccess | null>(null);
  const [name, setName] = useState("");
  const [scope, setScope] = useState<"read" | "control">("control");
  const [made, setMade] = useState<string | null>(null);
  const nameField = useRef<HTMLInputElement>(null);
  const load = useCallback(() => { void api.access().then(setAccess, (error) => view.report(messageOf(error))); }, [view]);
  useEffect(load, [load, view.roster]);
  const act = (work: Promise<unknown>) => void work.then(load, (error) => view.report(messageOf(error)));
  const create = () => act(api.createKey(name.trim(), scope, 90).then(({ token }) => { setMade(token); setName(""); }));
  const login = info ? `exp-code crew login --data-dir ${JSON.stringify(info.dataDir)}` : "exp-code crew login";
  return <>
    <SettingsSection title={t("sharing.settings.cli")} description={t("sharing.settings.cliLine")}>
      <SettingsRow title={t("sharing.settings.signIn")} stack><CopyBlock collapsed label={t("sharing.settings.signIn")} copyLabel={t("sharing.settings.copySignIn")} text={login} /></SettingsRow>
      {access?.keys.map((entry) => <KeyRow key={entry.id} entry={entry} onRevoke={() => act(api.revokeKey(entry.id))} />)}
      <SettingsRow title={t("sharing.settings.newKey")} stack>
        <form className="share-key-form" onSubmit={(event) => { event.preventDefault(); if (name.trim()) create(); else nameField.current?.focus(); }}>
          <input ref={nameField} aria-label={t("sharing.settings.keyName")} placeholder={t("sharing.settings.keyPlaceholder")} value={name} maxLength={80} onChange={(event) => setName(event.target.value)} />
          <Select<"read" | "control"> label={t("sharing.settings.keyScope")} value={scope} onChange={setScope} options={[
            { value: "control", label: t("sharing.settings.scope.control") },
            { value: "read", label: t("sharing.settings.scope.read") },
          ]} />
          <Button type="submit">{t("sharing.settings.newKey")}</Button>
        </form>
      </SettingsRow>
      {made && <SettingsRow title={t("sharing.settings.copyNow")} stack>
        <div className="flex flex-col items-start gap-2" role="status">
          <CopyBlock label={t("sharing.settings.newKey")} copyLabel={t("sharing.settings.copyNewKey")} text={made} />
          <Button onClick={() => setMade(null)}>{t("sharing.done")}</Button>
        </div>
      </SettingsRow>}
    </SettingsSection>
    {access && access.bots.length > 0 && <SettingsSection title={t("sharing.settings.cliBots")}>
      {access.bots.map((bot) => <SettingsRow key={bot.id} title={bot.name}>
        <Button aria-label={t("sharing.settings.stopBot", { name: bot.name })} onClick={() => act(api.setBotControl(bot.id, false))}>{t("common.remove")}</Button>
      </SettingsRow>)}
    </SettingsSection>}
    {access && access.paused.length > 0 && <SettingsSection title={t("sharing.settings.paused")}>
      {access.paused.map((entry) => <SettingsRow key={entry.id} title={entry.kind === "channel" ? `#${entry.name}` : entry.name} description={t("sharing.settings.pausedLine", { date: date(entry.at) })}>
        <Button aria-label={t("sharing.settings.resumeNamed", { name: entry.name })} onClick={() => act(api.setPaused({ kind: entry.kind, id: entry.id }, false))}>{t("sharing.settings.resume")}</Button>
      </SettingsRow>)}
    </SettingsSection>}
  </>;
}

/** Settings > Sharing: import, templates, export everything, and how scripts and MCP clients reach Crew. */
export function SharingSettings({ view }: { view: CrewView }) {
  const t = useT();
  const [info, setInfo] = useState<ControlInfo | null>(null);
  useEffect(() => { void api.control().then(setInfo, (error) => view.report(messageOf(error))); }, []);
  // The sharing dialog takes the sheet's place; closing it returns here.
  const go = openShareFromSettings;
  return <div className="share-settings">
    <SettingsSection>
      <SettingsRow title={t("sharing.settings.teams")} description={t("sharing.settings.teamsLine")} stack>
        <div className="flex flex-wrap gap-2">
          <Button onClick={() => go({ kind: "import" })}>{t("sharing.importAction")}</Button>
          <Button onClick={() => go({ kind: "gallery" })}>{t("sharing.templates")}</Button>
          <Button disabled={!view.roster.bots.length} onClick={() => go({ kind: "export", target: { kind: "team" } })}>{t("sharing.settings.exportAll")}</Button>
        </div>
      </SettingsRow>
    </SettingsSection>
    {/* Scripts, the command line and their keys are for people who write code: Advanced mode. */}
    {technicalNow() && <>
    <SettingsSection title={t("sharing.settings.scripts")} description={info?.running ? t("sharing.settings.scriptsLine") : t("sharing.settings.scriptsOff")}>
      {info && <SettingsRow title={t("sharing.settings.mcp")} stack>
        <CopyBlock collapsed label={t("sharing.settings.mcpLabel")} copyLabel={t("sharing.settings.copyMcp")} text={info.mcpConfig} />
      </SettingsRow>}
    </SettingsSection>
    {info?.running && <ControlSection view={view} info={info} />}
    </>}
  </div>;
}
