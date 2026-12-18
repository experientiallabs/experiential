import { useState, type MouseEvent } from "react";
import { ChevronRight, MoreHorizontal, Plus, X } from "lucide-react";
import type { CrewChat } from "../../../../shared.js";
import { ChatMenu, type MenuAction } from "../../ChatMenu.js";
import { openFinder, originOf, problemText, skillsApi, usageLine, useSkillsData, type SkillItem } from "./api.js";
import { useCrewFeatureEvent } from "../../view.js";
import { useSkillDialogs } from "./useSkillDialogs.js";

export function SkillSwitch({ on, label, disabled, toggle }: { on: boolean; label: string; disabled?: boolean; toggle: (on: boolean) => void }) {
  return <input type="checkbox" role="switch" className="skills-switch" checked={on} disabled={disabled} aria-label={label}
    onClick={(event) => event.stopPropagation()} onChange={(event) => toggle(event.target.checked)} />;
}

/** One bot's (or channel's) skills: its own, the library skills on its list, then the built-ins. */
export function SkillsTab({ chat, name }: { chat: CrewChat; name: string }) {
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
    setMenu({ at, label: `${item.name} actions`, actions: [
      { id: "view", label: "View", run: () => void dialogs.view(item) },
      ...(!library ? [{ id: "all", label: "Use on all bots", run: () => act(skillsApi.useOnAllBots(item.key)) }] : []),
      { id: "finder", label: "Show in Skill Finder", run: () => openFinder(library ? "library" : location) },
      library
        ? { id: "remove", label: "Take off this list", danger: true, separated: true, run: () => dialogs.confirm(`Take ${item.name} off ${name}?`, "The skill stays in the library for your other bots.", "Take off",
          async () => setNotice((await skillsApi.assign(location, item.name, false)).notice)) }
        : { id: "remove", label: "Remove", danger: true, separated: true, run: () => dialogs.confirm(`Remove ${item.name}?`, item.origin === "learned" ? `Removes the skill ${name} learned. Undo is in the Skill Finder.` : `Removes it from ${name}. Undo is in the Skill Finder.`, "Remove",
          async () => setNotice((await skillsApi.remove([item.key])).notice)) },
    ] });
  }
  const addActions: MenuAction[] = [
    { id: "new", label: "New skill...", run: () => dialogs.create(location, name) },
    { id: "folder", label: "Import folder...", run: () => void dialogs.run(skillsApi.importFolder(location)) },
    { id: "files", label: "Import files or archives...", run: () => void dialogs.run(skillsApi.importPicked(location)) },
    { id: "paste", label: "Paste SKILL.md...", run: () => dialogs.paste(location) },
    { id: "learn", label: "Save this conversation as a skill", separated: true, run: () => {
      setNotice("Reading the conversation...");
      act(skillsApi.learnNow(chat));
    } },
  ];

  const row = (item: SkillItem) => {
    const origin = originOf(item);
    return <div key={item.key} className="skills-row" data-off={item.on ? undefined : ""} onContextMenu={(event) => openMenu(event, item)}>
      <button type="button" className="skills-row-main" onClick={() => void dialogs.view(item, !item.on && !item.reviewed)} aria-label={`View ${item.name}`}>
        <span className="skills-row-title"><strong>{item.name}</strong><span title={origin.hint}>{item.reviewed ? origin.label : "Needs review"}</span></span>
        <span className="skills-row-description">{item.description}</span>
        {(item.plugin || item.origin !== "builtin") && <span className="skills-row-meta">{[item.plugin && `Plugin ${item.plugin}`, usageLine(item.usage)].filter(Boolean).join(" · ")}</span>}
      </button>
      <button type="button" className="icon-button skills-row-more" aria-label={`${item.name} actions`} aria-haspopup="menu" onClick={(event) => openMenu(event, item)}><MoreHorizontal size={14} /></button>
      <SkillSwitch on={item.on} label={`${item.on ? "Disable" : "Enable"} ${item.name}`} toggle={(on) => toggle(item, on)} />
    </div>;
  };

  if (problem && !data) return <p className="text-xs text-danger">{problem}</p>;
  if (!data) return <p className="text-xs text-muted">Loading...</p>;
  const waiting = data.proposals.length;
  return <div className="skills-tab">
    <div className="skills-tab-bar">
      <button type="button" className="button" aria-haspopup="menu" onClick={(event) => {
        const box = event.currentTarget.getBoundingClientRect();
        setMenu({ at: { x: box.left, y: box.bottom + 4 }, label: "Add a skill", actions: addActions });
      }}><Plus size={13} />Add</button>
      <button type="button" className="skills-link ml-auto" onClick={() => openFinder(location)}>Manage all skills</button>
    </div>
    {waiting > 0 && <div className="skills-proposals" role="status">
      <span>{waiting === 1 ? "1 proposal is waiting for review." : `${waiting} proposals are waiting for review.`}</span>
      {data.proposals.map((proposal) => <button key={proposal.id} type="button" className="skills-link" onClick={() => void dialogs.proposal(proposal.id)}>Review {proposal.name}</button>)}
    </div>}
    {notice && <p className="skills-notice" role="status">{notice}<button type="button" className="icon-button" aria-label="Dismiss" onClick={() => setNotice(null)}><X size={13} /></button></p>}
    <section aria-label={`${name}'s own skills`}>
      <h3>{chat.kind === "bot" ? `${name}'s skills` : "This channel's skills"}</h3>
      {data.own.length ? data.own.map(row) : <p className="skills-empty">No skills of its own yet.</p>}
    </section>
    <section aria-label="From the library">
      <h3>From the library</h3>
      {data.library.length ? data.library.map(row) : <p className="skills-empty">The library is empty.</p>}
      {data.available.length > 0 && (adding
        ? <select className="skills-select" autoFocus aria-label="Add a skill from the library" defaultValue="" onBlur={() => setAdding(false)}
          onChange={(event) => { setAdding(false); if (event.target.value) act(skillsApi.assign(location, event.target.value, true)); }}>
          <option value="" disabled>Add a skill from the library...</option>
          {data.available.map((entry) => <option key={entry.name} value={entry.name}>{entry.name}</option>)}
        </select>
        : <button type="button" className="skills-link mt-1" onClick={() => setAdding(true)}>Add from library ({data.available.length})</button>)}
    </section>
    <section aria-label="Built-in skills">
      <h3><button type="button" className="skills-disclosure" aria-expanded={showBuiltin} onClick={() => setShowBuiltin(!showBuiltin)}><ChevronRight size={12} aria-hidden="true" />Built-in ({data.builtin.length})</button></h3>
      {showBuiltin && data.builtin.map((item) => <button key={item.key} type="button" className="skills-row skills-row-main" onClick={() => void dialogs.view(item)}>
        <span className="skills-row-title"><strong>{item.name}</strong></span><span className="skills-row-description">{item.description}</span>
      </button>)}
    </section>
    {menu && <ChatMenu label={menu.label} at={menu.at} actions={menu.actions} close={() => setMenu(null)} />}
    {dialogs.dialog}
  </div>;
}
