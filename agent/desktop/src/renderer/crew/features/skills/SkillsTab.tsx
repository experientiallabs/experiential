import { useEffect, useState, type MouseEvent } from "react";
import { ChevronRight, MoreHorizontal, Play, Settings2, X } from "lucide-react";
import type { CrewChat, SkillRef, SkillSummary } from "../../../../shared.js";
import { Button, Menu, Switch, type Anchor } from "../../../ui/index.js";
import { menuEntries, type SkillMenuAction } from "./menu-entries.js";
import { openFinder, originOf, problemText, skillsApi, usageLine, useSkillsData, type SkillItem } from "./api.js";
import { useCrewFeatureEvent, useCrewView } from "../../view.js";
import { useSkillDialogs } from "./useSkillDialogs.js";
import { switchLabel } from "./FinderCanvas.js";
import { useT } from "../../locales/use-locale.js";
import { SkillName, titleOf } from "./SkillName.js";

export function SkillSwitch({ on, label, disabled, toggle }: { on: boolean; label: string; disabled?: boolean; toggle: (on: boolean) => void }) {
  return <Switch checked={on} disabled={disabled} label={label} onClick={(event) => event.stopPropagation()} onChange={(event) => toggle(event.target.checked)} />;
}

/** One bot's (or channel's) skills: its own, the library skills on its list, then the built-ins. */
export function SkillsTab({ chat, name }: { chat: CrewChat; name: string }) {
  const t = useT();
  const location = `${chat.kind}:${chat.id}`;
  const { data, problem } = useSkillsData(() => skillsApi.bot(chat), [chat.kind, chat.id]);
  const [notice, setNotice] = useState<string | null>(null);
  const [menu, setMenu] = useState<{ anchor: Anchor; actions: SkillMenuAction[]; label: string } | null>(null);
  const [showBuiltin, setShowBuiltin] = useState(false);
  const dialogs = useSkillDialogs(setNotice);
  useCrewFeatureEvent("skills", "learned", () => setNotice(null));
  // What this chat can run now (its own, library and built-in skills as the composer's /commands see them).
  const view = useCrewView();
  const conversationId = (chat.kind === "bot" ? view.roster.bots : view.roster.channels).find((entry) => entry.id === chat.id)?.conversationId;
  const [runnable, setRunnable] = useState<SkillSummary[]>([]);
  useEffect(() => { if (conversationId) void window.desktop.skills(conversationId).then(setRunnable, () => setRunnable([])); }, [conversationId, data]);
  const refOf = (item: SkillItem): SkillRef | undefined => item.on || item.origin === "builtin" ? runnable.find((entry) => entry.name === item.name && (entry.scope === "builtin") === (item.origin === "builtin")) : undefined;
  const runButton = (item: SkillItem) => {
    const ref = view.runSkill && view.selected?.kind === chat.kind && view.selected.id === chat.id ? refOf(item) : undefined;
    return ref && <button type="button" className="icon-button skills-row-run" aria-label={t("knowledge.skills.tab.run", { name: titleOf(item) })} title={t("knowledge.skills.tab.runHint")} onClick={() => view.runSkill!(ref)}><Play size={13} /></button>;
  };
  const act = (work: Promise<{ notice: string } | null>) => void work.then((result) => { if (result) setNotice(result.notice); }, (error) => setNotice(problemText(error)));

  function toggle(item: SkillItem, on: boolean) {
    if (item.origin === "library") return act(skillsApi.setOn(item.key, on, { forLocation: location }));
    if (on && !item.reviewed) return void dialogs.view(item, true);
    act(skillsApi.setOn(item.key, on));
  }
  function openMenu(event: MouseEvent, item: SkillItem) {
    event.preventDefault();
    const anchor: Anchor = event.type === "contextmenu" ? { x: event.clientX, y: event.clientY } : (event.currentTarget as HTMLElement).getBoundingClientRect();
    const library = item.origin === "library";
    setMenu({ anchor, label: t("knowledge.actions", { name: item.name }), actions: [
      { id: "view", label: t("knowledge.skills.tab.view"), run: () => void dialogs.view(item) },
      ...(!library ? [{ id: "all", label: t("knowledge.skills.tab.useOnAll"), run: () => act(skillsApi.useOnAllBots(item.key)) }] : []),
      { id: "finder", label: t("knowledge.skills.tab.showInFinder"), run: () => openFinder(library ? "library" : location) },
      library
        ? { id: "remove", label: t("knowledge.skills.tab.takeOff"), danger: true, separated: true, run: () => dialogs.confirm(t("knowledge.skills.tab.takeOffTitle", { skill: titleOf(item), bot: name }),
          t("knowledge.skills.tab.takeOffDetail"), t("knowledge.skills.tab.takeOffAction"),
          async () => setNotice((await skillsApi.assign(location, item.name, false)).notice)) }
        : { id: "remove", label: t("common.remove"), danger: true, separated: true, run: () => dialogs.confirm(t("knowledge.skills.finder.removeOne", { name: titleOf(item) }),
          t(item.origin === "learned" ? "knowledge.skills.tab.removeLearned" : "knowledge.skills.tab.removeOwn", { bot: name }), t("common.remove"),
          async () => setNotice((await skillsApi.remove([item.key])).notice)) },
    ] });
  }
  /** One skill. Its origin shows only where it differs from the section (a learned skill among its own), its usage only once used. */
  const row = (item: SkillItem, section: SkillItem["origin"]) => {
    const origin = originOf(item);
    const tag = !item.reviewed ? t("knowledge.skills.needsReview") : item.origin !== section && item.origin !== "imported" ? origin.label : null;
    const meta = [item.plugin && t("knowledge.skills.tab.plugin", { name: item.plugin }), item.usage?.count ? usageLine(item.usage) : null].filter(Boolean).join(" · ");
    return <div key={item.key} className="skills-row" data-off={item.on ? undefined : ""} onContextMenu={(event) => openMenu(event, item)}>
      <button type="button" className="skills-row-main" onClick={() => void dialogs.view(item, !item.on && !item.reviewed)} aria-label={t("knowledge.skills.tab.viewSkill", { name: titleOf(item) })}>
        <span className="skills-row-title"><SkillName item={item} withId={false} />{tag && <span title={origin.hint}>{tag}</span>}</span>
        <span className="skills-row-description">{item.description}</span>
        {meta && <span className="skills-row-meta">{meta}</span>}
      </button>
      {runButton(item)}
      <button type="button" className="icon-button skills-row-more" aria-label={t("knowledge.actions", { name: titleOf(item) })} aria-haspopup="menu" onClick={(event) => openMenu(event, item)}><MoreHorizontal size={14} /></button>
      <SkillSwitch on={item.on} label={switchLabel(item.on, titleOf(item), false)} toggle={(on) => toggle(item, on)} />
    </div>;
  };

  if (problem && !data) return <p className="text-xs text-danger">{problem}</p>;
  if (!data) return <p className="text-xs text-muted">{t("knowledge.loading")}</p>;
  const waiting = data.proposals.length;
  return <div className="skills-tab">
    {/* The section's one action: the Skill Finder at this bot, where its Add menu creates, imports and pastes skills. */}
    <Button size="sm" variant="ghost" icon={<Settings2 size={14} />} className="self-start" aria-haspopup="dialog" onClick={() => openFinder(location)}>{t("crew.profile.manageSkills")}</Button>
    {waiting > 0 && <div className="skills-proposals" role="status">
      <span>{t("knowledge.skills.tab.waiting", { count: waiting })}</span>
      {data.proposals.map((proposal) => <button key={proposal.id} type="button" className="skills-link" onClick={() => void dialogs.proposal(proposal.id)}>{t("knowledge.skills.tab.reviewName", { name: proposal.name })}</button>)}
    </div>}
    {notice && <p className="skills-notice" role="status">{notice}<button type="button" className="icon-button" aria-label={t("knowledge.dismiss")} onClick={() => setNotice(null)}><X size={13} /></button></p>}
    <section aria-label={t("knowledge.skills.tab.ownLabel", { name })}>
      <h3>{chat.kind === "bot" ? t("knowledge.skills.tab.botSkills", { name }) : t("knowledge.skills.tab.channelSkills")}</h3>
      {data.own.length ? data.own.map((item) => row(item, "own")) : <p className="skills-empty">{t("knowledge.skills.tab.noOwn")}</p>}
    </section>
    <section aria-label={t("knowledge.skills.canvas.fromLibrary")}>
      <h3>{t("knowledge.skills.canvas.fromLibrary")}</h3>
      {data.library.length ? data.library.map((item) => row(item, "library")) : <p className="skills-empty">{t("knowledge.skills.tab.libraryEmpty")}</p>}
      {data.available.length > 0 && <button type="button" className="skills-link mt-1" aria-haspopup="menu" onClick={(event) => setMenu({ anchor: event.currentTarget.getBoundingClientRect(), label: t("knowledge.skills.tab.addFromLibraryLabel"),
        actions: data.available.map((entry) => ({ id: entry.name, label: titleOf({ name: entry.name, origin: "library" }), run: () => act(skillsApi.assign(location, entry.name, true)) })) })}>{t("knowledge.skills.tab.addFromLibrary", { count: data.available.length })}</button>}
    </section>
    <section aria-label={t("knowledge.skills.tab.builtinLabel")}>
      <h3><button type="button" className="skills-disclosure" aria-expanded={showBuiltin} onClick={() => setShowBuiltin(!showBuiltin)}><ChevronRight size={12} aria-hidden="true" />{t("knowledge.skills.tab.builtin", { count: data.builtin.length })}</button></h3>
      {showBuiltin && data.builtin.map((item) => <div key={item.key} className="skills-row">
        <button type="button" className="skills-row-main" onClick={() => void dialogs.view(item)} aria-label={t("knowledge.skills.tab.viewSkill", { name: titleOf(item) })}>
          <span className="skills-row-title"><SkillName item={item} withId={false} /></span><span className="skills-row-description">{item.description}</span>
        </button>
        {runButton(item)}
      </div>)}
    </section>
    {menu && <Menu label={menu.label} anchor={menu.anchor} entries={menuEntries(menu.actions)} close={() => setMenu(null)} />}
    {dialogs.dialog}
  </div>;
}
