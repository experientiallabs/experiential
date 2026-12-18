import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { X } from "lucide-react";
import { crewColors, type CrewBot, type CrewBotDraft, type CrewFolder, type CrewChannel, type CrewChannelDraft, type CrewResponder, type DesktopModel, type PromotionStatus } from "../../shared.js";
import { ModelPicker } from "../components/ModelPicker.js";
import { BotAvatar } from "./Avatar.js";
import { useT } from "./locales/use-locale.js";
import type { BotPreset, ShareApi } from "../../main/crew-features/share.js";
import { crewFeature, useCrewView } from "./view.js";

const share = crewFeature<ShareApi>("share");
import { botTemplates, nextFreeName, templateCategories } from "./gallery/templates.js";
import { categoryLabel, localTemplate } from "./gallery/template-text.js";
import { AvatarPicker } from "./settings-panel/AvatarPicker.js";

function CrewDialog({ title, close, submit, busy, action, children }: {
  title: string; close: () => void; submit: () => Promise<void>; busy: boolean; action: string; children: ReactNode;
}) {
  const t = useT();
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
      <header><h2>{title}</h2><button type="button" className="icon-button ms-auto" aria-label={t("crew.editor.close")} onClick={() => dialog.current?.close()}><X size={16} /></button></header>
      <div className="crew-fields">
        {children}
        {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      </div>
      <footer>
        <button type="button" className="button" onClick={() => dialog.current?.close()}>{t("common.cancel")}</button>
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
  const t = useT();
  const [draft, setDraft] = useState<CrewBotDraft>(bot
    ? { name: bot.name, role: bot.role, personality: bot.personality, model: bot.model, color: bot.color, avatar: bot.avatar }
    : { name: "", role: "", personality: "", model: defaultModel, color: crewColors[0], ...(folder ? { settings: { folder } } : {}) });
  const [busy, setBusy] = useState(false);
  // One "Start from" list: the gallery's bots, then bots the person saved as templates (with their skills).
  const [template, setTemplate] = useState("");
  const [savedPresets, setSavedPresets] = useState<BotPreset[]>([]);
  const { roster } = useCrewView();
  const set = (change: Partial<CrewBotDraft>) => setDraft((current) => ({ ...current, ...change }));
  useEffect(() => { if (!bot) void share.presets().then((list) => setSavedPresets(list.filter((entry) => entry.source === "saved")), () => setSavedPresets([])); }, [bot]);
  const savedPreset = template.startsWith("saved:") ? savedPresets.find((entry) => `saved:${entry.id}` === template) ?? null : null;
  // A template fills who the bot is; a name the person typed themselves is kept.
  function startFrom(value: string) {
    const previous = botTemplates.find((entry) => `gallery:${entry.name}` === template);
    setTemplate(value);
    const keepName = draft.name.trim() && draft.name !== (previous && nextFreeName(previous.name, roster.bots));
    const preset = savedPresets.find((entry) => `saved:${entry.id}` === value);
    if (preset) { set({ name: keepName ? draft.name : nextFreeName(preset.name, roster.bots), role: preset.role, personality: preset.personality, color: preset.color }); return; }
    const found = botTemplates.find((entry) => `gallery:${entry.name}` === value);
    if (!found) return;
    const chosen = localTemplate(found);
    set({
      name: keepName ? draft.name : nextFreeName(chosen.name, roster.bots), role: chosen.role, personality: chosen.personality, color: chosen.color,
      settings: { ...draft.settings, replyStyle: chosen.replyStyle },
    });
  }
  async function removePreset() {
    if (!savedPreset) return;
    await share.removeTemplate(savedPreset.id);
    setSavedPresets((current) => current.filter((entry) => entry.id !== savedPreset.id));
    setTemplate("");
  }
  async function submit() {
    setBusy(true);
    try {
      const created = await window.desktop.crew.saveBot(bot?.id ?? null, draft);
      if (!bot && savedPreset?.skills.length) await share.applyPreset(created.id, savedPreset.id);
      saved(created);
    } finally { setBusy(false); }
  }
  return <CrewDialog title={bot ? t("crew.editor.editNamed", { name: bot.name }) : t("crew.sidebar.newBot")} action={bot ? t("common.save") : t("crew.editor.createBot")} close={close} submit={submit} busy={busy}>
    {!bot && <div className="crew-field">
      <label htmlFor="crew-start-from">{t("shellui.editor.startFrom")}</label>
      <div className="flex items-center gap-2">
        <select id="crew-start-from" className="min-w-0 flex-1" value={template} onChange={(event) => startFrom(event.target.value)}>
          <option value="">{t("shellui.editor.blankBot")}</option>
          {templateCategories.map((category) => <optgroup key={category} label={categoryLabel(category)}>
            {botTemplates.filter((entry) => entry.category === category).map((entry) => <option key={entry.name} value={`gallery:${entry.name}`}>{entry.name} ({localTemplate(entry).role})</option>)}
          </optgroup>)}
          {savedPresets.length > 0 && <optgroup label={t("shellui.editor.saved")}>
            {savedPresets.map((entry) => <option key={entry.id} value={`saved:${entry.id}`}>{entry.role ? `${entry.role} (${entry.name})` : entry.name}</option>)}
          </optgroup>}
        </select>
        {savedPreset && <button type="button" className="button" onClick={() => void removePreset()}>{t("common.remove")}</button>}
      </div>
      {savedPreset && <span className="crew-field-hint">{savedPreset.skills.length ? t("shellui.editor.fillsWithSkills", { count: savedPreset.skills.length, skills: savedPreset.skills.join(", ") }) : t("shellui.editor.fills")}</span>}
    </div>}
    <div className="flex items-center gap-4">
      <AvatarPicker bot={{ name: draft.name, color: draft.color }} value={draft.avatar ?? { kind: "initial" }}
        onChange={(avatar, color) => set(color ? { avatar, color } : { avatar })} />
      <label className="crew-field flex-1">{t("crew.editor.name")}<input value={draft.name} maxLength={40} required autoFocus onChange={(event) => set({ name: event.target.value })} placeholder="Nova" /></label>
    </div>
    <label className="crew-field">{t("crew.editor.role")}<input value={draft.role} maxLength={80} onChange={(event) => set({ role: event.target.value })} placeholder={t("crew.editor.rolePlaceholder")} /></label>
    <label className="crew-field">{t("crew.editor.personality")}
      <span className="crew-field-hint">{t("crew.editor.personalityHint")}</span>
      <textarea value={draft.personality} maxLength={4000} onChange={(event) => set({ personality: event.target.value })} placeholder={t("crew.editor.personalityPlaceholder")} />
    </label>
    <div className="crew-field">{t("crew.editor.model")}
      <ModelPicker models={models} promotionStatus={promotionStatus} value={draft.model} onChange={(model) => set({ model })} disabled={!models.length} />
    </div>
    <fieldset className="crew-field"><legend className="mb-1.5">{t("crew.editor.color")}</legend>
      <div className="crew-colors">{crewColors.map((color) => <label key={color} aria-label={t(`color.${color}`)}>
        <input type="radio" name="bot-color" value={color} checked={draft.color === color} onChange={() => set({ color })} />
        <BotAvatar bot={{ name: draft.name || "?", color }} size={26} />
      </label>)}</div>
    </fieldset>
  </CrewDialog>;
}

const responders = [
  { value: "lead", label: "crew.editor.responder.lead", hint: "crew.editor.responder.leadHint" },
  { value: "everyone", label: "crew.editor.responder.everyone", hint: "crew.editor.responder.everyoneHint" },
  { value: "mentioned", label: "crew.editor.responder.mentioned", hint: "crew.editor.responder.mentionedHint" },
  { value: "auto", label: "crew.editor.responder.auto", hint: "crew.editor.responder.autoHint" },
] as const;

export function ChannelEditor({ channel, bots, close, saved }: {
  channel: CrewChannel | null; bots: CrewBot[]; close: () => void; saved: (channel: CrewChannel) => void;
}) {
  const t = useT();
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
  const responderHint = responders.find((option) => option.value === draft.responder)?.hint;
  return <CrewDialog title={channel ? t("crew.editor.editNamed", { name: channel.name }) : t("crew.sidebar.newChannel")} action={channel ? t("common.save") : t("crew.editor.createChannel")} close={close} submit={submit} busy={busy}>
    <label className="crew-field">{t("crew.editor.channelName")}<input value={draft.name} maxLength={60} required autoFocus onChange={(event) => set({ name: event.target.value })} placeholder={t("crew.editor.channelNamePlaceholder")} /></label>
    <label className="crew-field">{t("crew.editor.lead")}
      <span className="crew-field-hint">{t("crew.editor.leadHint")}</span>
      <select value={draft.leadId} onChange={(event) => set({ leadId: event.target.value })}>
        {bots.map((bot) => <option key={bot.id} value={bot.id}>{bot.name}{bot.role ? t("crew.editor.roleSuffix", { role: bot.role }) : ""}</option>)}
      </select>
    </label>
    <fieldset className="crew-field"><legend className="mb-1.5">{t("crew.profile.members")}</legend>
      <div className="crew-members">{bots.filter((bot) => bot.id !== draft.leadId).map((bot) => <label key={bot.id}>
        <input type="checkbox" checked={draft.memberIds.includes(bot.id)}
          onChange={(event) => set({ memberIds: event.target.checked ? [...draft.memberIds, bot.id] : draft.memberIds.filter((id) => id !== bot.id) })} />
        <BotAvatar bot={bot} size={24} /><span>{bot.name}</span><span className="text-xs text-muted">{bot.role}</span>
      </label>)}</div>
    </fieldset>
    <label className="crew-field">{t("crew.editor.whoAnswers")}
      <select value={draft.responder} onChange={(event) => set({ responder: event.target.value as CrewResponder })}>
        {responders.map((option) => <option key={option.value} value={option.value}>{t(option.label)}</option>)}
      </select>
      <span className="crew-field-hint">{responderHint && t(responderHint)}</span>
    </label>
    <label className="crew-field">{t("crew.editor.sharedInstructions")}
      <span className="crew-field-hint">{t("crew.editor.sharedInstructionsHint")}</span>
      <textarea value={draft.instructions} maxLength={4000} onChange={(event) => set({ instructions: event.target.value })} placeholder={t("crew.editor.instructionsPlaceholder")} />
    </label>
    <div className="crew-field">{t("crew.profile.folder")}
      {channel ? <span className="crew-field-hint">{t("crew.editor.folderKept", { folder: draft.folder.kind === "project" ? draft.folder.path : t("crew.privateFolder") })}</span>
        : <div className="flex items-center gap-2">
          <span className="min-w-0 flex-1 truncate font-normal text-muted" title={draft.folder.kind === "project" ? draft.folder.path : undefined}>{draft.folder.kind === "project" ? draft.folder.path : t("crew.privateFolder")}</span>
          {draft.folder.kind === "project" && <button type="button" className="button" onClick={() => set({ folder: { kind: "private" } })}>{t("crew.editor.usePrivateFolder")}</button>}
          <button type="button" className="button" onClick={() => void chooseFolder()}>{t("crew.editor.chooseProjectFolder")}</button>
        </div>}
    </div>
  </CrewDialog>;
}
