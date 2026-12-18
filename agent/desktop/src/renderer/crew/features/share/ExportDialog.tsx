import { useEffect, useState } from "react";
import type { ExportSummary, ExportTarget, ShareApi } from "../../../../main/crew-features/share.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { BotAvatar } from "../../Avatar.js";
import { crewFeature } from "../../view.js";
import { messageOf, Problem, ShareDialog } from "./ShareDialog.js";
import { openShare } from "./store.js";
import { useT } from "../../locales/use-locale.js";

const api = crewFeature<ShareApi>("share");

/** What an export holds, then Save file, Save as template or Copy. */
export function ExportDialog({ target: initial, close }: { target: ExportTarget; close: () => void }) {
  const t = useT();
  const modelName = useModelName();
  const [target, setTarget] = useState(initial);
  const [summary, setSummary] = useState<ExportSummary | null>(null);
  const [problem, setProblem] = useState("");
  // `templates`: the result saved a template, so the line offers to open them.
  const [done, setDone] = useState<{ text: string; templates?: boolean } | null>(null);
  const [busy, setBusy] = useState(false);
  const [showText, setShowText] = useState<string | null>(null);
  const team = target.kind === "team";
  const [name, setName] = useState(team ? target.name ?? t("sharing.export.defaultName") : "");
  useEffect(() => {
    let current = true;
    void api.summary(target).then((value) => { if (current) { setSummary(value); setProblem(""); } }, (error) => { if (current) setProblem(messageOf(error)); });
    return () => { current = false; };
  }, [target]);

  async function act(action: () => Promise<{ text: string; templates?: boolean } | null>) {
    setBusy(true); setProblem(""); setDone(null);
    try { const result = await action(); if (result) setDone(result); }
    catch (error) { setProblem(messageOf(error)); }
    finally { setBusy(false); }
  }
  const title = summary ? t("sharing.export.titleNamed", { name: summary.name }) : t("sharing.export.title");
  const removed = summary?.removedSecrets ?? 0;
  return <ShareDialog title={title} close={close} footer={<>
    <button type="button" className="button me-auto" disabled={!summary || busy} onClick={() => void act(async () => {
      const text = showText ?? await api.preview(target);
      setShowText(text);
      await window.desktop.copyText(text);
      return { text: t("sharing.export.copied") };
    })}>{t("sharing.copy")}</button>
    <button type="button" className="button" disabled={!summary || busy || removed > 0} title={removed ? t("sharing.export.removeFirst") : undefined}
      onClick={() => openShare({ kind: "publish", target })}>{t("sharing.export.publish")}</button>
    <button type="button" className="button" disabled={!summary || busy} onClick={() => void act(async () => {
      const card = await api.saveTemplate(target);
      return { text: t("sharing.export.savedTemplate", { name: card.name }), templates: true };
    })}>{t("sharing.saveTemplate")}</button>
    <button type="button" className="button primary" disabled={!summary || busy} onClick={() => void act(async () => {
      const saved = await api.saveFile(target);
      return saved ? { text: t("sharing.savedTo", { path: saved.path }) } : null;
    })}>{t("sharing.saveFile")}</button>
  </>}>
    {team && <label className="crew-field">{t("sharing.export.teamName")}
      <input value={name} maxLength={60} onChange={(event) => setName(event.target.value)}
        onBlur={() => setTarget({ kind: "team", name: name.trim() || t("sharing.export.defaultName") })} onKeyDown={(event) => { if (event.key === "Enter") setTarget({ kind: "team", name: name.trim() || t("sharing.export.defaultName") }); }} />
    </label>}
    {summary && <section aria-label={t("sharing.export.included")}>
      <h3>{summary.kind === "team" ? t("sharing.export.teamCounts", { bots: t("sharing.count.bot", { count: summary.bots.length }), channels: t("sharing.count.channel", { count: summary.channels.length }) }) : summary.kind === "channel" ? t("sharing.export.channelBots", { name: summary.name, count: summary.bots.length }) : t("sharing.export.profile")}</h3>
      <div className="share-list">
        {summary.bots.map((bot) => <div className="share-row" key={bot.name}>
          <BotAvatar bot={bot} size={32} />
          <span className="share-row-copy"><strong>{bot.name}</strong>
            <span>{[bot.role, bot.model ? modelName(bot.model) : "", bot.skills.length ? t("sharing.count.skill", { count: bot.skills.length }) : ""].filter(Boolean).join(" · ")}</span>
            {bot.connectors.length > 0 && <span>{t("sharing.export.uses", { names: bot.connectors.join(", ") })}</span>}
          </span>
        </div>)}
        {summary.channels.map((channel) => <div className="share-row" key={channel.name}>
          <span className="share-row-copy"><strong>#{channel.name}</strong><span>{t("sharing.leads", { lead: channel.lead, members: channel.members.join(", ") })}</span></span>
        </div>)}
      </div>
    </section>}
    <p className="text-xs leading-5 text-muted">{t("sharing.export.never")}{removed ? ` ${t("sharing.export.willRemove", { count: removed })}` : ""}</p>
    {showText !== null && <pre className="share-preview" aria-label={t("sharing.crewFile")}>{showText}</pre>}
    {done && <p role="status" className="text-xs text-ink-soft">{done.text}{done.templates && <> <button type="button" className="underline" onClick={() => openShare({ kind: "gallery" })}>{t("sharing.export.openTemplates")}</button></>}</p>}
    <Problem text={problem} />
  </ShareDialog>;
}
