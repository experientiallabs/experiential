import { useCallback, useEffect, useState } from "react";
import { Copy } from "lucide-react";
import type { ControlAccess, ControlInfo, ControlTokenView, ShareApi } from "../../../../main/crew-features/share.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { messageOf } from "./ShareDialog.js";
import { openShare } from "./store.js";
import { t, useT } from "../../locales/use-locale.js";

const api = crewFeature<ShareApi>("share");

function CopyBlock({ label, copyLabel, text }: { label: string; copyLabel: string; text: string }) {
  const t = useT();
  const [copied, setCopied] = useState(false);
  return <div className="share-code">
    <pre dir="ltr" aria-label={label}>{text}</pre>
    <button className="icon-button" aria-label={copyLabel} title={copied ? t("sharing.copied") : t("sharing.copy")}
      onClick={() => void window.desktop.copyText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); })}><Copy size={14} /></button>
  </div>;
}

const date = (at: number | null) => at === null ? t("sharing.settings.never") : new Date(at).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
const ORIGINS = new Set(["paired", "created", "serve", "bot"]);
const originText = (origin: string) => ORIGINS.has(origin) ? t(`sharing.settings.origin.${origin}`) : origin;

function KeyRow({ entry, onRevoke }: { entry: ControlTokenView; onRevoke(): void }) {
  const t = useT();
  const facts = { scope: t(entry.scope === "read" ? "sharing.settings.scope.read" : "sharing.settings.scope.control"), origin: originText(entry.origin), used: date(entry.lastUsedAt) };
  return <div className="share-row items-center">
    <div className="share-row-copy">
      <strong>{entry.name}</strong>
      <span>{entry.expiresAt !== null ? t("sharing.settings.keyLineEnds", { ...facts, ends: date(entry.expiresAt) }) : t("sharing.settings.keyLine", facts)}</span>
    </div>
    <button className="button" aria-label={t("sharing.settings.revokeNamed", { name: entry.name })} onClick={onRevoke}>{t("sharing.settings.revoke")}</button>
  </div>;
}

/** Keys of the control socket, bots allowed to use it, paused bots and channels. */
function ControlSection({ view, info }: { view: CrewView; info: ControlInfo | null }) {
  const t = useT();
  const [access, setAccess] = useState<ControlAccess | null>(null);
  const [name, setName] = useState("");
  const [scope, setScope] = useState<"read" | "control">("control");
  const [made, setMade] = useState<string | null>(null);
  const load = useCallback(() => { void api.access().then(setAccess, (error) => view.report(messageOf(error))); }, [view]);
  useEffect(load, [load, view.roster]);
  const act = (work: Promise<unknown>) => void work.then(load, (error) => view.report(messageOf(error)));
  const create = () => act(api.createKey(name.trim(), scope, 90).then(({ token }) => { setMade(token); setName(""); }));
  const login = info ? `exp-code crew login --data-dir ${JSON.stringify(info.dataDir)}` : "exp-code crew login";
  return <section className="flex flex-col gap-3" aria-label={t("sharing.settings.cli")}>
    <h3 className="text-[13px] font-semibold">{t("sharing.settings.cli")}</h3>
    <p className="text-xs leading-5 text-muted">{t("sharing.settings.cliLine")}</p>
    <CopyBlock label={t("sharing.settings.signIn")} copyLabel={t("sharing.settings.copySignIn")} text={login} />
    {access && access.keys.length > 0 && <div className="share-list" aria-label={t("sharing.settings.keys")}>
      {access.keys.map((entry) => <KeyRow key={entry.id} entry={entry} onRevoke={() => act(api.revokeKey(entry.id))} />)}
    </div>}
    <form className="share-link" onSubmit={(event) => { event.preventDefault(); if (name.trim()) create(); }}>
      <input aria-label={t("sharing.settings.keyName")} placeholder={t("sharing.settings.keyPlaceholder")} value={name} maxLength={80} onChange={(event) => setName(event.target.value)} />
      <select aria-label={t("sharing.settings.keyScope")} className="flex-none rounded-[6px] border border-line-strong bg-surface px-2 text-[13px] text-ink" value={scope} onChange={(event) => setScope(event.target.value as "read" | "control")}>
        <option value="control">{t("sharing.settings.scope.control")}</option>
        <option value="read">{t("sharing.settings.scope.read")}</option>
      </select>
      <button className="button" type="submit" disabled={!name.trim()}>{t("sharing.settings.newKey")}</button>
    </form>
    {made && <div className="flex flex-col gap-2" role="status">
      <span className="text-xs font-medium">{t("sharing.settings.copyNow")}</span>
      <CopyBlock label={t("sharing.settings.newKey")} copyLabel={t("sharing.settings.copyNewKey")} text={made} />
      <div><button className="button" onClick={() => setMade(null)}>{t("sharing.done")}</button></div>
    </div>}
    {access && access.bots.length > 0 && <div className="flex flex-col gap-1">
      <span className="text-xs font-medium">{t("sharing.settings.cliBots")}</span>
      <div className="share-list">{access.bots.map((bot) => <div className="share-row items-center" key={bot.id}>
        <div className="share-row-copy"><strong>{bot.name}</strong></div>
        <button className="button" aria-label={t("sharing.settings.stopBot", { name: bot.name })} onClick={() => act(api.setBotControl(bot.id, false))}>{t("common.remove")}</button>
      </div>)}</div>
    </div>}
    {access && access.paused.length > 0 && <div className="flex flex-col gap-1">
      <span className="text-xs font-medium">{t("sharing.settings.paused")}</span>
      <div className="share-list">{access.paused.map((entry) => <div className="share-row items-center" key={entry.id}>
        <div className="share-row-copy"><strong>{entry.kind === "channel" ? `#${entry.name}` : entry.name}</strong><span>{t("sharing.settings.pausedLine", { date: date(entry.at) })}</span></div>
        <button className="button" aria-label={t("sharing.settings.resumeNamed", { name: entry.name })} onClick={() => act(api.setPaused({ kind: entry.kind, id: entry.id }, false))}>{t("sharing.settings.resume")}</button>
      </div>)}</div>
    </div>}
  </section>;
}

/** Settings → Sharing: import, templates, export everything, and how scripts and MCP clients reach Crew. */
export function SharingSettings({ view }: { view: CrewView }) {
  const t = useT();
  const [info, setInfo] = useState<ControlInfo | null>(null);
  useEffect(() => { void api.control().then(setInfo, (error) => view.report(messageOf(error))); }, []);
  // The sharing dialog opens over Settings; closing it returns here.
  const go = openShare;
  return <div className="flex flex-col gap-6">
    <section className="flex flex-col gap-3" aria-label={t("sharing.settings.teams")}>
      <h3 className="text-[13px] font-semibold">{t("sharing.settings.teams")}</h3>
      <div className="flex flex-wrap gap-2">
        <button className="button" onClick={() => go({ kind: "import" })}>{t("sharing.importAction")}</button>
        <button className="button" onClick={() => go({ kind: "gallery" })}>{t("sharing.templates")}</button>
        <button className="button" disabled={!view.roster.bots.length} onClick={() => go({ kind: "export", target: { kind: "team" } })}>{t("sharing.settings.exportAll")}</button>
      </div>
    </section>
    <section className="flex flex-col gap-3" aria-label={t("sharing.settings.scripts")}>
      <h3 className="text-[13px] font-semibold">{t("sharing.settings.scripts")}</h3>
      <p className="text-xs leading-5 text-muted">{info?.running ? t("sharing.settings.scriptsLine") : t("sharing.settings.scriptsOff")}</p>
      {info && <>
        <span className="text-xs font-medium">{t("sharing.settings.mcp")}</span>
        <CopyBlock label={t("sharing.settings.mcpLabel")} copyLabel={t("sharing.settings.copyMcp")} text={info.mcpConfig} />
      </>}
    </section>
    {info?.running && <ControlSection view={view} info={info} />}
  </div>;
}
