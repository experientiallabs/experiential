import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { X } from "lucide-react";
import { crewColors, type CrewBot, type CrewBotDraft, type CrewFolder, type CrewChannel, type CrewChannelDraft, type CrewResponder, type DesktopModel, type PromotionStatus } from "../../shared.js";
import { ModelPicker } from "../components/ModelPicker.js";
import { BotAvatar } from "./Avatar.js";
import { botTemplates, nextFreeName, templateCategories } from "./gallery/templates.js";
import { AvatarPicker } from "./settings-panel/AvatarPicker.js";
import { useCrewView } from "./view.js";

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

export function BotEditor({ bot, folder, models, promotionStatus, defaultModel, close, saved }: {
  /** For a new bot: where its threads work (chosen from a place). */
  folder?: CrewFolder;
  bot: CrewBot | null; models: DesktopModel[]; promotionStatus: PromotionStatus; defaultModel: string;
  close: () => void; saved: (bot: CrewBot) => void;
}) {
  const [draft, setDraft] = useState<CrewBotDraft>(bot
    ? { name: bot.name, role: bot.role, personality: bot.personality, model: bot.model, color: bot.color, avatar: bot.avatar }
    : { name: "", role: "", personality: "", model: defaultModel, color: crewColors[0], ...(folder ? { settings: { folder } } : {}) });
  const [busy, setBusy] = useState(false);
  const [template, setTemplate] = useState("");
  const { roster } = useCrewView();
  const set = (change: Partial<CrewBotDraft>) => setDraft((current) => ({ ...current, ...change }));
  // A template fills who the bot is; a name the person typed themselves is kept.
  function startFrom(name: string) {
    const previous = botTemplates.find((entry) => entry.name === template);
    const chosen = botTemplates.find((entry) => entry.name === name);
    setTemplate(name);
    if (!chosen) return;
    const keepName = draft.name.trim() && draft.name !== (previous && nextFreeName(previous.name, roster.bots));
    set({
      name: keepName ? draft.name : nextFreeName(chosen.name, roster.bots), role: chosen.role, personality: chosen.personality, color: chosen.color,
      settings: { ...draft.settings, replyStyle: chosen.replyStyle },
    });
  }
  async function submit() {
    setBusy(true);
    try { saved(await window.desktop.crew.saveBot(bot?.id ?? null, draft)); }
    finally { setBusy(false); }
  }
  return <CrewDialog title={bot ? `Edit ${bot.name}` : "New bot"} action={bot ? "Save" : "Create bot"} close={close} submit={submit} busy={busy}>
    {!bot && <label className="crew-field">Start from
      <select value={template} onChange={(event) => startFrom(event.target.value)}>
        <option value="">Blank bot</option>
        {templateCategories.map((category) => <optgroup key={category} label={category}>
          {botTemplates.filter((entry) => entry.category === category).map((entry) => <option key={entry.name} value={entry.name}>{entry.name} ({entry.role})</option>)}
        </optgroup>)}
      </select>
    </label>}
    <div className="flex items-center gap-4">
      <AvatarPicker bot={{ name: draft.name, color: draft.color }} value={draft.avatar ?? { kind: "initial" }}
        onChange={(avatar, color) => set(color ? { avatar, color } : { avatar })} />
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

const responders = [
  { value: "lead", label: "The lead", hint: "The lead answers every message and hands work to the others." },
  { value: "mentioned", label: "Whoever is mentioned", hint: "A member you @mention answers; otherwise the lead." },
  { value: "auto", label: "Automatic", hint: "A member you @mention answers; otherwise whoever answered last, else the lead." },
] as const;

export function ChannelEditor({ channel, bots, close, saved }: {
  channel: CrewChannel | null; bots: CrewBot[]; close: () => void; saved: (channel: CrewChannel) => void;
}) {
  const [draft, setDraft] = useState<CrewChannelDraft & Required<Pick<CrewChannelDraft, "instructions" | "folder" | "responder">>>(channel
    ? { name: channel.name, leadId: channel.leadId, memberIds: [...channel.memberIds], instructions: channel.instructions, folder: channel.folder, responder: channel.responder }
    : { name: "", leadId: bots[0]?.id ?? "", memberIds: bots.slice(1).map((bot) => bot.id), instructions: "", folder: { kind: "private" }, responder: "lead" });
  const [busy, setBusy] = useState(false);
  const set = (change: Partial<typeof draft>) => setDraft((current) => ({ ...current, ...change }));
  async function submit() {
    setBusy(true);
    try { saved(await window.desktop.crew.saveChannel(channel?.id ?? null, { ...draft, memberIds: draft.memberIds.filter((id) => id !== draft.leadId) })); }
    finally { setBusy(false); }
  }
  async function chooseFolder() {
    const opened = await window.desktop.chooseWorkspace();
    if (opened) set({ folder: { kind: "project", path: opened.workspace } });
  }
  return <CrewDialog title={channel ? `Edit ${channel.name}` : "New channel"} action={channel ? "Save" : "Create channel"} close={close} submit={submit} busy={busy}>
    <label className="crew-field">Channel name<input value={draft.name} maxLength={60} required autoFocus onChange={(event) => set({ name: event.target.value })} placeholder="Launch" /></label>
    <label className="crew-field">Lead
      <span className="crew-field-hint">The lead answers in the channel and hands work to the other members.</span>
      <select value={draft.leadId} onChange={(event) => set({ leadId: event.target.value })}>
        {bots.map((bot) => <option key={bot.id} value={bot.id}>{bot.name}{bot.role ? ` (${bot.role})` : ""}</option>)}
      </select>
    </label>
    <fieldset className="crew-field"><legend className="mb-1.5">Members</legend>
      <div className="crew-members">{bots.filter((bot) => bot.id !== draft.leadId).map((bot) => <label key={bot.id}>
        <input type="checkbox" checked={draft.memberIds.includes(bot.id)}
          onChange={(event) => set({ memberIds: event.target.checked ? [...draft.memberIds, bot.id] : draft.memberIds.filter((id) => id !== bot.id) })} />
        <BotAvatar bot={bot} size={24} /><span>{bot.name}</span><span className="text-xs text-muted">{bot.role}</span>
      </label>)}</div>
    </fieldset>
    <label className="crew-field">Who answers
      <select value={draft.responder} onChange={(event) => set({ responder: event.target.value as CrewResponder })}>
        {responders.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
      </select>
      <span className="crew-field-hint">{responders.find((option) => option.value === draft.responder)?.hint}</span>
    </label>
    <label className="crew-field">Shared instructions
      <span className="crew-field-hint">Every member reads these in this channel, beside its own personality.</span>
      <textarea value={draft.instructions} maxLength={4000} onChange={(event) => set({ instructions: event.target.value })} placeholder="We are launching a note-taking app in March. Keep answers short." />
    </label>
    <div className="crew-field">Folder
      {channel ? <span className="crew-field-hint">{draft.folder.kind === "project" ? draft.folder.path : "A private folder of the app"}. A channel keeps the folder it was created with.</span>
        : <div className="flex items-center gap-2">
          <span className="min-w-0 flex-1 truncate font-normal text-muted" title={draft.folder.kind === "project" ? draft.folder.path : undefined}>{draft.folder.kind === "project" ? draft.folder.path : "A private folder of the app"}</span>
          {draft.folder.kind === "project" && <button type="button" className="button" onClick={() => set({ folder: { kind: "private" } })}>Use a private folder</button>}
          <button type="button" className="button" onClick={() => void chooseFolder()}>Choose project folder</button>
        </div>}
    </div>
  </CrewDialog>;
}
