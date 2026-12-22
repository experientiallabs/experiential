import { useEffect, useState, type MouseEvent } from "react";
import { ChevronRight, MoreHorizontal, Play, Settings2, SquareSlash, X } from "lucide-react";
import type { CrewChat, SkillRef, SkillSummary } from "../../../../shared.js";
import { Button, Menu, Switch, type Anchor } from "../../../ui/index.js";
import { menuEntries, type SkillMenuAction } from "./menu-entries.js";
import { openFinder, originOf, problemText, skillsApi, useSkillsData, type SkillItem } from "./api.js";
import { CommandDialog, ProjectSkills, ProposalsRegion, RowFacts } from "./BotSkillsParts.js";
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
  const [writing, setWriting] = useState(false);
  const dialogs = useSkillDialogs(setNotice);
  useCrewFeatureEvent("skills", "learned", () => setNotice(null));
  // What this chat can run now (its own, library and built-in skills as the composer's /commands see them).
  const view = useCrewView();
  const botName = (id: string | undefined) => id ? view.roster.bots.find((bot) => bot.id === id)?.name : undefined;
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
    const tag = !item.reviewed ? t("knowledge.skills.needsReview") : item.personRules ? t("skills2.rulesTag") : item.department ? item.department
      : item.origin !== section && item.origin !== "imported" && item.origin !== "learned" ? origin.label : null;
    const hint = item.personRules ? t("skills2.rulesHint") : item.department ? t("skills2.departmentHint", { department: item.department }) : origin.hint;
    return <div key={item.key} className="skills-row" data-off={item.on ? undefined : ""} onContextMenu={(event) => openMenu(event, item)}>
      <button type="button" className="skills-row-main" onClick={() => void dialogs.view(item, !item.on && !item.reviewed)} aria-label={t("knowledge.skills.tab.viewSkill", { name: titleOf(item) })}>
        <span className="skills-row-title"><SkillName item={item} withId={false} />{tag && <span title={hint}>{tag}</span>}</span>
        <span className="skills-row-description">{item.description}</span>
        <RowFacts item={item} botName={botName} usage={item.on} />
      </button>
      {runButton(item)}
      <button type="button" className="icon-button skills-row-more" aria-label={t("knowledge.actions", { name: titleOf(item) })} aria-haspopup="menu" onClick={(event) => openMenu(event, item)}><MoreHorizontal size={14} /></button>
      <SkillSwitch on={item.on} label={switchLabel(item.on, titleOf(item), false)} toggle={(on) => toggle(item, on)} />
    </div>;
  };

  if (problem && !data) return <p className="text-xs text-danger">{problem}</p>;
  if (!data) return <p className="text-xs text-muted">{t("knowledge.loading")}</p>;
  const own = data.own.filter((item) => item.origin !== "learned");
  const learned = data.own.filter((item) => item.origin === "learned");
  const manageLibrary = <button type="button" className="skills-link" onClick={() => openFinder("library")}>{t("skills2.manageLibrary")}</button>;
  return <div className="skills-tab">
    {/* The section's actions: the Skill Finder at this bot (its Add menu creates, imports and pastes skills), and a /command of its own. */}
    <div className="flex flex-wrap gap-2">
      <Button size="sm" variant="ghost" icon={<Settings2 size={14} />} aria-haspopup="dialog" onClick={() => openFinder(location)}>{t("crew.profile.manageSkills")}</Button>
      <Button size="sm" variant="ghost" icon={<SquareSlash size={14} />} aria-haspopup="dialog" onClick={() => setWriting(true)}>{t("skills2.command.write")}</Button>
    </div>
    <ProposalsRegion proposals={data.proposals} dialogs={dialogs} say={setNotice} />
    {notice && <p className="skills-notice" role="status">{notice}<button type="button" className="icon-button" aria-label={t("knowledge.dismiss")} onClick={() => setNotice(null)}><X size={13} /></button></p>}
    <section aria-label={t("knowledge.skills.tab.ownLabel", { name })}>
      <h3>{chat.kind === "bot" ? t("knowledge.skills.tab.botSkills", { name }) : t("knowledge.skills.tab.channelSkills")}</h3>
      {own.length ? own.map((item) => row(item, "own")) : <p className="skills-empty">{t("knowledge.skills.tab.noOwn")}</p>}
    </section>
    {learned.length > 0 && <section aria-label={t("skills2.learned")}>
      <h3>{t("skills2.learned")}</h3>
      <p className="skills-hint">{t(data.proposalsAllowed ? "skills2.learnedHint" : "skills2.learnedHintOff", { bot: name })}</p>
      {learned.map((item) => row(item, "learned"))}
    </section>}
    <section aria-label={t("knowledge.skills.canvas.fromLibrary")}>
      <h3>{t("knowledge.skills.canvas.fromLibrary")}</h3>
      {data.library.length ? data.library.map((item) => row(item, "library"))
        : <p className="skills-empty">{data.available.length ? t("skills2.noneOnList") : t("knowledge.skills.tab.libraryEmpty")} {!data.available.length && manageLibrary}</p>}
      {data.library.length > 0 && !data.available.length && <p className="skills-empty">{t("skills2.allOnList")} {manageLibrary}</p>}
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
    <ProjectSkills items={data.project} location={location} bot={name} dialogs={dialogs} say={setNotice} />
    {writing && <CommandDialog location={location} close={() => setWriting(false)} saved={setNotice} />}
    {menu && <Menu label={menu.label} anchor={menu.anchor} entries={menuEntries(menu.actions)} close={() => setMenu(null)} />}
    {dialogs.dialog}
  </div>;
}
