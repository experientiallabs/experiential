import { useState, type MouseEvent } from "react";
import { ChevronRight, MoreHorizontal, Plus, X } from "lucide-react";
import type { CrewChat } from "../../../../shared.js";
import { ChatMenu, type MenuAction } from "../../ChatMenu.js";
import { openFinder, originOf, problemText, skillsApi, usageLine, useSkillsData, type SkillItem } from "./api.js";
import { useCrewFeatureEvent } from "../../view.js";
import { useSkillDialogs } from "./useSkillDialogs.js";
import { switchLabel } from "./FinderCanvas.js";
import { useT } from "../../locales/use-locale.js";

export function SkillSwitch({ on, label, disabled, toggle }: { on: boolean; label: string; disabled?: boolean; toggle: (on: boolean) => void }) {
  return <input type="checkbox" role="switch" className="skills-switch" checked={on} disabled={disabled} aria-label={label}
    onClick={(event) => event.stopPropagation()} onChange={(event) => toggle(event.target.checked)} />;
}

/** One bot's (or channel's) skills: its own, the library skills on its list, then the built-ins. */
export function SkillsTab({ chat, name }: { chat: CrewChat; name: string }) {
  const t = useT();
  const location = `${chat.kind}:${chat.id}`;
  const { data, problem } = useSkillsData(() => skillsApi.bot(chat), [chat.kind, chat.id]);
  const [notice, setNotice] = useState<string | null>(null);
  const [menu, setMenu] = useState<{ at: { x: number; y: number }; actions: MenuAction[]; label: string } | null>(null);
  const [adding, setAdding] = useState(false);
  const [showBuiltin, setShowBuiltin] = useState(false);
  const dialogs = useSkillDialogs(setNotice);
  useCrewFeatureEvent("skills", "learned", () => setNotice(null));
  const act = (work: Promise<{ notice: string } | null>) => void work.then((result) => { if (result) setNotice(result.notice); }, (error) => setNotice(problemText(error)));

  function toggle(item: SkillItem, on: boolean) {
    if (item.origin === "library") return act(skillsApi.setOn(item.key, on, { forLocation: location }));
    if (on && !item.reviewed) return void dialogs.view(item, true);
    act(skillsApi.setOn(item.key, on));
  }
  function openMenu(event: MouseEvent, item: SkillItem) {
    event.preventDefault();
    const box = (event.currentTarget as HTMLElement).getBoundingClientRect();
    const at = event.type === "contextmenu" ? { x: event.clientX, y: event.clientY } : { x: box.right - 180, y: box.bottom + 4 };
    const library = item.origin === "library";
    setMenu({ at, label: t("knowledge.actions", { name: item.name }), actions: [
      { id: "view", label: t("knowledge.skills.tab.view"), run: () => void dialogs.view(item) },
      ...(!library ? [{ id: "all", label: t("knowledge.skills.tab.useOnAll"), run: () => act(skillsApi.useOnAllBots(item.key)) }] : []),
      { id: "finder", label: t("knowledge.skills.tab.showInFinder"), run: () => openFinder(library ? "library" : location) },
      library
        ? { id: "remove", label: t("knowledge.skills.tab.takeOff"), danger: true, separated: true, run: () => dialogs.confirm(t("knowledge.skills.tab.takeOffTitle", { skill: item.name, bot: name }),
          t("knowledge.skills.tab.takeOffDetail"), t("knowledge.skills.tab.takeOffAction"),
          async () => setNotice((await skillsApi.assign(location, item.name, false)).notice)) }
        : { id: "remove", label: t("common.remove"), danger: true, separated: true, run: () => dialogs.confirm(t("knowledge.skills.finder.removeOne", { name: item.name }),
          t(item.origin === "learned" ? "knowledge.skills.tab.removeLearned" : "knowledge.skills.tab.removeOwn", { bot: name }), t("common.remove"),
          async () => setNotice((await skillsApi.remove([item.key])).notice)) },
    ] });
  }
  const addActions: MenuAction[] = [
    { id: "new", label: t("knowledge.skills.menu.new"), run: () => dialogs.create(location, name) },
    { id: "folder", label: t("knowledge.skills.menu.importFolder"), run: () => void dialogs.run(skillsApi.importFolder(location)) },
    { id: "files", label: t("knowledge.skills.menu.importFiles"), run: () => void dialogs.run(skillsApi.importPicked(location)) },
    { id: "paste", label: t("knowledge.skills.menu.pasteText"), run: () => dialogs.paste(location) },
    { id: "learn", label: t("knowledge.skills.tab.learn"), separated: true, run: () => {
      setNotice(t("knowledge.skills.tab.reading"));
      act(skillsApi.learnNow(chat));
    } },
  ];

  const row = (item: SkillItem) => {
    const origin = originOf(item);
    return <div key={item.key} className="skills-row" data-off={item.on ? undefined : ""} onContextMenu={(event) => openMenu(event, item)}>
      <button type="button" className="skills-row-main" onClick={() => void dialogs.view(item, !item.on && !item.reviewed)} aria-label={t("knowledge.skills.tab.viewSkill", { name: item.name })}>
        <span className="skills-row-title"><strong>{item.name}</strong><span title={origin.hint}>{item.reviewed ? origin.label : t("knowledge.skills.needsReview")}</span></span>
        <span className="skills-row-description">{item.description}</span>
        {(item.plugin || item.origin !== "builtin") && <span className="skills-row-meta">{[item.plugin && t("knowledge.skills.tab.plugin", { name: item.plugin }), usageLine(item.usage)].filter(Boolean).join(" · ")}</span>}
      </button>
      <button type="button" className="icon-button skills-row-more" aria-label={t("knowledge.actions", { name: item.name })} aria-haspopup="menu" onClick={(event) => openMenu(event, item)}><MoreHorizontal size={14} /></button>
      <SkillSwitch on={item.on} label={switchLabel(item.on, item.name, false)} toggle={(on) => toggle(item, on)} />
    </div>;
  };

  if (problem && !data) return <p className="text-xs text-danger">{problem}</p>;
  if (!data) return <p className="text-xs text-muted">{t("knowledge.loading")}</p>;
  const waiting = data.proposals.length;
  return <div className="skills-tab">
    <div className="skills-tab-bar">
      <button type="button" className="button" aria-haspopup="menu" onClick={(event) => {
        const box = event.currentTarget.getBoundingClientRect();
        setMenu({ at: { x: box.left, y: box.bottom + 4 }, label: t("knowledge.skills.tab.addSkill"), actions: addActions });
      }}><Plus size={13} />{t("knowledge.add")}</button>
      <button type="button" className="skills-link ms-auto" onClick={() => openFinder(location)}>{t("knowledge.skills.tab.manageAll")}</button>
    </div>
    {waiting > 0 && <div className="skills-proposals" role="status">
      <span>{t("knowledge.skills.tab.waiting", { count: waiting })}</span>
      {data.proposals.map((proposal) => <button key={proposal.id} type="button" className="skills-link" onClick={() => void dialogs.proposal(proposal.id)}>{t("knowledge.skills.tab.reviewName", { name: proposal.name })}</button>)}
    </div>}
    {notice && <p className="skills-notice" role="status">{notice}<button type="button" className="icon-button" aria-label={t("knowledge.dismiss")} onClick={() => setNotice(null)}><X size={13} /></button></p>}
    <section aria-label={t("knowledge.skills.tab.ownLabel", { name })}>
      <h3>{chat.kind === "bot" ? t("knowledge.skills.tab.botSkills", { name }) : t("knowledge.skills.tab.channelSkills")}</h3>
      {data.own.length ? data.own.map(row) : <p className="skills-empty">{t("knowledge.skills.tab.noOwn")}</p>}
    </section>
    <section aria-label={t("knowledge.skills.canvas.fromLibrary")}>
      <h3>{t("knowledge.skills.canvas.fromLibrary")}</h3>
      {data.library.length ? data.library.map(row) : <p className="skills-empty">{t("knowledge.skills.tab.libraryEmpty")}</p>}
      {data.available.length > 0 && (adding
        ? <select className="skills-select" autoFocus aria-label={t("knowledge.skills.tab.addFromLibraryLabel")} defaultValue="" onBlur={() => setAdding(false)}
          onChange={(event) => { setAdding(false); if (event.target.value) act(skillsApi.assign(location, event.target.value, true)); }}>
          <option value="" disabled>{t("knowledge.skills.tab.addFromLibraryChoose")}</option>
          {data.available.map((entry) => <option key={entry.name} value={entry.name}>{entry.name}</option>)}
        </select>
        : <button type="button" className="skills-link mt-1" onClick={() => setAdding(true)}>{t("knowledge.skills.tab.addFromLibrary", { count: data.available.length })}</button>)}
    </section>
    <section aria-label={t("knowledge.skills.tab.builtinLabel")}>
      <h3><button type="button" className="skills-disclosure" aria-expanded={showBuiltin} onClick={() => setShowBuiltin(!showBuiltin)}><ChevronRight size={12} aria-hidden="true" />{t("knowledge.skills.tab.builtin", { count: data.builtin.length })}</button></h3>
      {showBuiltin && data.builtin.map((item) => <button key={item.key} type="button" className="skills-row skills-row-main" onClick={() => void dialogs.view(item)}>
        <span className="skills-row-title"><strong>{item.name}</strong></span><span className="skills-row-description">{item.description}</span>
      </button>)}
    </section>
    {menu && <ChatMenu label={menu.label} at={menu.at} actions={menu.actions} close={() => setMenu(null)} />}
    {dialogs.dialog}
  </div>;
}
