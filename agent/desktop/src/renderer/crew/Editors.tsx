import { ChevronDown } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { Button, Dialog, Select, type SelectOption } from "../ui/index.js";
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

/** A Crew form in the shared Dialog: the first field takes focus, a failed save shows its message under the fields. */
function CrewDialog({ title, close, submit, busy, blocked, action, dirty, children }: {
  title: string; close: () => void; submit: () => Promise<void>; busy: boolean; action: string; dirty: boolean; children: ReactNode;
  /** Why the form cannot be saved yet (no models while signed out); the button waits and the reason is shown where it applies. */
  blocked?: boolean;
}) {
  const t = useT();
  const [problem, setProblem] = useState("");
  async function onSubmit() {
    setProblem("");
    try { await submit(); } catch (error) { setProblem((error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "")); }
  }
  return <Dialog title={title} onClose={close} onSubmit={() => void onSubmit()} dirty={dirty} closeLabel={t("crew.editor.close")}
    footer={<>
      <Button onClick={close}>{t("common.cancel")}</Button>
      <Button type="submit" variant="primary" disabled={busy || blocked}>{action}</Button>
    </>}>
    <div className="crew-fields">
      {children}
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    </div>
  </Dialog>;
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
  const startOptions: SelectOption<string>[] = [
    { value: "", label: t("shellui.editor.blankBot") },
    ...templateCategories.flatMap((category) => botTemplates.filter((entry) => entry.category === category)
      .map((entry) => ({ value: `gallery:${entry.name}`, label: entry.name, hint: `${categoryLabel(category)} · ${localTemplate(entry).role}` }))),
    ...savedPresets.map((entry) => ({ value: `saved:${entry.id}`, label: entry.name, hint: entry.role ? `${t("shellui.editor.saved")} · ${entry.role}` : t("shellui.editor.saved") })),
  ];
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
  // Without models (signed out, no connection) a bot cannot be made: the model field says so, never a schema error.
  const noModels = !models.length && !draft.model;
  return <CrewDialog title={bot ? t("crew.editor.editNamed", { name: bot.name }) : t("crew.sidebar.newBot")} action={bot ? t("common.save") : t("crew.editor.createBot")} close={close} submit={submit} busy={busy} blocked={noModels} dirty={!!draft.name.trim() || !!draft.role.trim() || !!draft.personality.trim()}>
    {!bot && <div className="crew-field">
      <span>{t("shellui.editor.startFrom")}</span>
      <div className="flex items-center gap-2">
        <Select id="crew-start-from" className="min-w-0 flex-1" label={t("shellui.editor.startFrom")} value={template} onChange={startFrom} options={startOptions} />
        {savedPreset && <Button onClick={() => void removePreset()}>{t("common.remove")}</Button>}
      </div>
      {savedPreset && <span className="crew-field-hint">{savedPreset.skills.length ? t("shellui.editor.fillsWithSkills", { count: savedPreset.skills.length, skills: savedPreset.skills.join(", ") }) : t("shellui.editor.fills")}</span>}
    </div>}
    {/* The face on its own row, so every label shares one left edge; its initial follows the typed name. */}
    <div className="crew-editor-face">
      <AvatarPicker bot={{ name: draft.name, color: draft.color }} value={draft.avatar ?? { kind: "initial" }}
        onChange={(avatar, color) => set(color ? { avatar, color } : { avatar })} />
    </div>
    <label className="crew-field">{t("crew.editor.name")}<input value={draft.name} maxLength={40} required autoFocus onChange={(event) => set({ name: event.target.value })} placeholder={t("crew.editor.name")} /></label>
    <label className="crew-field">{t("crew.editor.role")}<input value={draft.role} maxLength={80} onChange={(event) => set({ role: event.target.value })} placeholder={t("crew.editor.rolePlaceholder")} /></label>
    <label className="crew-field">{t("crew.editor.personality")}
      <textarea value={draft.personality} maxLength={4000} onChange={(event) => set({ personality: event.target.value })} placeholder={t("crew.editor.personalityPlaceholder")} />
    </label>
    <div className="crew-field crew-field-model">{t("crew.editor.model")}
      <ModelPicker models={models} promotionStatus={promotionStatus} value={draft.model} onChange={(model) => set({ model })} disabled={!models.length} />
      {noModels && <span className="crew-field-hint" role="status">{t("discovery.signInForModels")}</span>}
    </div>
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
  const [more, setMore] = useState(false);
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
  return <CrewDialog title={channel ? t("crew.editor.editNamed", { name: channel.name }) : t("crew.sidebar.newChannel")} action={channel ? t("common.save") : t("crew.editor.createChannel")} close={close} submit={submit} busy={busy} dirty={!!draft.name.trim() || !!draft.instructions.trim()}>
    <label className="crew-field">{t("crew.editor.channelName")}<input value={draft.name} maxLength={60} required autoFocus onChange={(event) => set({ name: event.target.value })} placeholder={t("crew.editor.channelNamePlaceholder")} /></label>
    <div className="crew-field">{t("crew.editor.lead")}
      <Select label={t("crew.editor.lead")} value={draft.leadId} onChange={(leadId) => set({ leadId })}
        options={bots.map((bot) => ({ value: bot.id, label: bot.name, ...(bot.role ? { hint: bot.role } : {}) }))} />
    </div>
    <fieldset className="crew-field"><legend className="mb-1.5">{t("crew.profile.members")}</legend>
      <div className="crew-members">{bots.filter((bot) => bot.id !== draft.leadId).map((bot) => <label key={bot.id}>
        <input type="checkbox" className="ui-check-box" checked={draft.memberIds.includes(bot.id)}
          onChange={(event) => set({ memberIds: event.target.checked ? [...draft.memberIds, bot.id] : draft.memberIds.filter((id) => id !== bot.id) })} />
        <BotAvatar bot={bot} size={24} /><span>{bot.name}</span><span className="text-meta text-muted">{bot.role}</span>
      </label>)}</div>
    </fieldset>
    {/* A first channel needs a name and its bots; who answers, shared instructions and the folder wait behind More. */}
    {!channel && !more && <button type="button" className="crew-field-more" aria-expanded={false} onClick={() => setMore(true)}>{t("ui.more")}<ChevronDown size={14} aria-hidden="true" /></button>}
    {(channel || more) && <>
    <div className="crew-field">{t("crew.editor.whoAnswers")}
      <Select<CrewResponder> label={t("crew.editor.whoAnswers")} value={draft.responder} onChange={(responder) => set({ responder })}
        options={responders.map((option) => ({ value: option.value, label: t(option.label), hint: t(option.hint) }))} />
    </div>
    <label className="crew-field">{t("crew.editor.sharedInstructions")}
      <textarea value={draft.instructions} maxLength={4000} onChange={(event) => set({ instructions: event.target.value })} placeholder={t("crew.editor.instructionsPlaceholder")} />
    </label>
    <div className="crew-field">{t("crew.profile.folder")}
      {channel ? <span className="crew-field-hint" title={draft.folder.kind === "project" ? draft.folder.path : undefined}>{draft.folder.kind === "project" ? draft.folder.path : t("crew.privateFolder")}</span>
        : <div className="flex items-center gap-2">
          <span className="min-w-0 flex-1 truncate font-normal text-muted" title={draft.folder.kind === "project" ? draft.folder.path : undefined}>{draft.folder.kind === "project" ? draft.folder.path : t("crew.privateFolder")}</span>
          {draft.folder.kind === "project" && <Button size="sm" onClick={() => set({ folder: { kind: "private" } })}>{t("crew.editor.usePrivateFolder")}</Button>}
          <Button size="sm" onClick={() => void chooseFolder()}>{t("crew.editor.chooseProjectFolder")}</Button>
        </div>}
    </div>
    </>}
  </CrewDialog>;
}
