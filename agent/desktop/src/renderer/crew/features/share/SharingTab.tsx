import { useCallback, useEffect, useState } from "react";
import { ChevronRight } from "lucide-react";
import { Button, useToast } from "../../../ui/index.js";
import type { ShareApi } from "../../../../main/crew-features/share.js";
import type { CrewBot, CrewChannel, SkillDraft } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { messageOf } from "./ShareDialog.js";
import { openShare } from "./store.js";
import { useT } from "../../locales/use-locale.js";

const api = crewFeature<ShareApi>("share");

/** Skills an import brought that wait for the user to read and turn on. */
function WaitingSkills({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const [skills, setSkills] = useState<SkillDraft[]>([]);
  const [busy, setBusy] = useState(false);
  const report = view.report;
  const load = useCallback(() => void api.pendingSkills(bot.id).then(setSkills, (error) => report(messageOf(error))), [bot.id, report]);
  useEffect(load, [load]);
  useCrewFeatureEvent("share", "skills-changed", (payload) => { if ((payload as { botId?: string })?.botId === bot.id) load(); });
  async function act(action: () => Promise<unknown>) {
    setBusy(true);
    try { await action(); } catch (error) { view.report(messageOf(error)); } finally { setBusy(false); load(); }
  }
  if (!skills.length) return null;
  return <section aria-label={t("sharing.tab.waiting")}>
    <div className="flex items-center"><h3>{t("sharing.tab.waiting")}</h3>
      {skills.length > 1 && <Button size="sm" variant="ghost" className="ms-auto" disabled={busy} onClick={() => void act(() => api.enableSkills(bot.id, null))}>{t("sharing.tab.allOn")}</Button>}</div>
    <div className="share-list">
      {skills.map((skill) => <details key={skill.name} className="tools-disclosure py-1">
        <summary><ChevronRight size={13} /><span className="min-w-0 flex-1 truncate text-[13px] font-medium text-ink">{skill.name}</span></summary>
        <p className="mt-1 text-xs leading-5 text-muted">{skill.description}</p>
        <pre className="share-preview mt-2">{skill.instructions}</pre>
        <div className="mt-2 flex gap-2">
          <Button size="sm" variant="primary" disabled={busy} onClick={() => void act(() => api.enableSkills(bot.id, [skill.name]))}>{t("sharing.tab.turnOn")}</Button>
          <Button size="sm" disabled={busy} onClick={() => void act(() => api.discardSkills(bot.id, [skill.name]))}>{t("sharing.tab.discard")}</Button>
        </div>
      </details>)}
    </div>
  </section>;
}

/** A bot's own skills, each one click from the app's library, where every bot and chat can use it. */
function OwnSkills({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const [names, setNames] = useState<string[]>([]);
  const [shared, setShared] = useState<Set<string>>(new Set());
  const report = view.report;
  const load = useCallback(() => void window.desktop.skills(bot.conversationId).then((list) => {
    setNames(list.filter((skill) => skill.scope === "chat").map((skill) => skill.name));
    setShared(new Set(list.filter((skill) => skill.scope === "app").map((skill) => skill.name)));
  }, (error) => report(messageOf(error))), [bot.conversationId, report]);
  useEffect(load, [load]);
  useCrewFeatureEvent("share", "skills-changed", (payload) => { if ((payload as { botId?: string })?.botId === bot.id) load(); });
  async function addToLibrary(name: string) {
    try {
      const draft = await window.desktop.readSkill(bot.conversationId, { scope: "chat", name });
      await window.desktop.saveSkill(null, "app", draft, true);
      load();
    } catch (error) { report(messageOf(error)); }
  }
  if (!names.length) return null;
  return <section aria-label={t("sharing.tab.shareSkills")} className="flex flex-col gap-1">
    <h3>{t("sharing.tab.ownSkills")}</h3>
    <div className="share-list">
      {names.map((name) => <div key={name} className="share-row items-center">
        <span className="share-row-copy"><strong>{name}</strong></span>
        {shared.has(name) ? <span className="share-row-aside">{t("sharing.tab.inLibrary")}</span>
          : <Button size="sm" onClick={() => void addToLibrary(name)} aria-label={t("sharing.tab.addNamed", { name })}>{t("sharing.tab.add")}</Button>}
      </div>)}
    </div>
  </section>;
}

/** The Sharing tab of a bot's or channel's profile: export, save as template, and skills waiting from an import. */
export function SharingTab({ bot, channel, view }: { bot?: CrewBot; channel?: CrewChannel; view: CrewView }) {
  const t = useT();
  const target = bot ? { kind: "bot" as const, id: bot.id } : { kind: "channel" as const, id: channel!.id };
  const name = bot?.name ?? channel?.name ?? "";
  const toast = useToast();
  return <div className="flex flex-col gap-6">
    <section aria-label={t("sharing.tab.share")} className="flex flex-col gap-2">
      <h3>{t("sharing.tab.share")}</h3>
      <p className="text-xs leading-5 text-muted">{bot ? t("sharing.tab.botShort") : t("sharing.tab.channelShort")}</p>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" onClick={() => openShare({ kind: "export", target })}>{t("sharing.exportAction")}</Button>
        <Button size="sm" onClick={() => void api.saveTemplate(target).then((card) => toast.push(t("sharing.tab.saved", { name: card.name })), (error) => view.report(messageOf(error)))}>{t("sharing.saveTemplate")}</Button>
      </div>
    </section>
    <section aria-label={t("sharing.tab.conversation")} className="flex flex-col gap-2">
      <h3>{t("sharing.tab.conversation")}</h3>
      <div><Button size="sm" onClick={() => void api.exportConversation(bot ? { kind: "bot", id: bot.id } : { kind: "channel", id: channel!.id }).catch((error) => view.report(messageOf(error)))}>{t("sharing.tab.markdown")}</Button></div>
    </section>
    {bot && <WaitingSkills bot={bot} view={view} />}
    {bot && <OwnSkills bot={bot} view={view} />}
  </div>;
}
