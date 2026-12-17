import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { X } from "lucide-react";
import { crewColors, type CrewBot, type CrewBotDraft, type CrewTeam, type CrewTeamDraft, type DesktopModel, type PromotionStatus } from "../../shared.js";
import { ModelPicker } from "../components/ModelPicker.js";
import { BotAvatar } from "./Avatar.js";

function CrewDialog({ title, close, submit, busy, action, children }: {
  title: string; close: () => void; submit: () => Promise<void>; busy: boolean; action: string; children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => { dialog.current?.showModal(); }, []);
  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    setProblem("");
    try { await submit(); } catch (error) { setProblem((error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "")); }
  }
  return <dialog ref={dialog} className="crew-dialog" aria-label={title} onClose={close}>
    <form onSubmit={(event) => void onSubmit(event)}>
      <header><h2>{title}</h2><button type="button" className="icon-button ml-auto" aria-label="Close" onClick={() => dialog.current?.close()}><X size={16} /></button></header>
      <div className="crew-fields">
        {children}
        {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      </div>
      <footer>
        <button type="button" className="button" onClick={() => dialog.current?.close()}>Cancel</button>
        <button type="submit" className="button primary" disabled={busy}>{action}</button>
      </footer>
    </form>
  </dialog>;
}

export function BotEditor({ bot, models, promotionStatus, defaultModel, close, saved }: {
  bot: CrewBot | null; models: DesktopModel[]; promotionStatus: PromotionStatus; defaultModel: string;
  close: () => void; saved: (bot: CrewBot) => void;
}) {
  const [draft, setDraft] = useState<CrewBotDraft>(bot
    ? { name: bot.name, role: bot.role, personality: bot.personality, model: bot.model, color: bot.color }
    : { name: "", role: "", personality: "", model: defaultModel, color: crewColors[0] });
  const [busy, setBusy] = useState(false);
  const set = (change: Partial<CrewBotDraft>) => setDraft((current) => ({ ...current, ...change }));
  async function submit() {
    setBusy(true);
    try { saved(await window.desktop.crew.saveBot(bot?.id ?? null, draft)); }
    finally { setBusy(false); }
  }
  return <CrewDialog title={bot ? `Edit ${bot.name}` : "New bot"} action={bot ? "Save" : "Create bot"} close={close} submit={submit} busy={busy}>
    <div className="flex items-center gap-4">
      <BotAvatar bot={{ name: draft.name || "?", color: draft.color }} size={48} />
      <label className="crew-field flex-1">Name<input value={draft.name} maxLength={40} required autoFocus onChange={(event) => set({ name: event.target.value })} placeholder="Nova" /></label>
    </div>
    <label className="crew-field">Role<input value={draft.role} maxLength={80} onChange={(event) => set({ role: event.target.value })} placeholder="Engineer, researcher, writer..." /></label>
    <label className="crew-field">Personality
      <span className="crew-field-hint">Who the bot is and how it works. It reads this before every message.</span>
      <textarea value={draft.personality} maxLength={4000} onChange={(event) => set({ personality: event.target.value })} placeholder="You are direct and thorough. You check your work before answering." />
    </label>
    <div className="crew-field">Model
      <ModelPicker models={models} promotionStatus={promotionStatus} value={draft.model} onChange={(model) => set({ model })} disabled={!models.length} />
    </div>
    <fieldset className="crew-field"><legend className="mb-1.5">Color</legend>
      <div className="crew-colors">{crewColors.map((color) => <label key={color} aria-label={color}>
        <input type="radio" name="bot-color" value={color} checked={draft.color === color} onChange={() => set({ color })} />
        <BotAvatar bot={{ name: draft.name || "?", color }} size={26} />
      </label>)}</div>
    </fieldset>
  </CrewDialog>;
}

export function TeamEditor({ team, bots, close, saved }: {
  team: CrewTeam | null; bots: CrewBot[]; close: () => void; saved: (team: CrewTeam) => void;
}) {
  const [draft, setDraft] = useState<CrewTeamDraft>(team
    ? { name: team.name, leadId: team.leadId, memberIds: [...team.memberIds] }
    : { name: "", leadId: bots[0]?.id ?? "", memberIds: bots.slice(1).map((bot) => bot.id) });
  const [busy, setBusy] = useState(false);
  async function submit() {
    setBusy(true);
    try { saved(await window.desktop.crew.saveTeam(team?.id ?? null, { ...draft, memberIds: draft.memberIds.filter((id) => id !== draft.leadId) })); }
    finally { setBusy(false); }
  }
  return <CrewDialog title={team ? `Edit ${team.name}` : "New team"} action={team ? "Save" : "Create team"} close={close} submit={submit} busy={busy}>
    <label className="crew-field">Team name<input value={draft.name} maxLength={60} required autoFocus onChange={(event) => setDraft({ ...draft, name: event.target.value })} placeholder="Launch team" /></label>
    <label className="crew-field">Lead
      <span className="crew-field-hint">The lead answers in the group chat and hands work to its teammates.</span>
      <select value={draft.leadId} onChange={(event) => setDraft({ ...draft, leadId: event.target.value })}>
        {bots.map((bot) => <option key={bot.id} value={bot.id}>{bot.name}{bot.role ? ` (${bot.role})` : ""}</option>)}
      </select>
    </label>
    <fieldset className="crew-field"><legend className="mb-1.5">Teammates</legend>
      <div className="crew-members">{bots.filter((bot) => bot.id !== draft.leadId).map((bot) => <label key={bot.id}>
        <input type="checkbox" checked={draft.memberIds.includes(bot.id)}
          onChange={(event) => setDraft({ ...draft, memberIds: event.target.checked ? [...draft.memberIds, bot.id] : draft.memberIds.filter((id) => id !== bot.id) })} />
        <BotAvatar bot={bot} size={24} /><span>{bot.name}</span><span className="text-xs text-muted">{bot.role}</span>
      </label>)}</div>
    </fieldset>
  </CrewDialog>;
}
