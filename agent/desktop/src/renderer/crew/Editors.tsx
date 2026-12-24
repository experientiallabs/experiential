import { ChevronDown } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { Button, Dialog, Select, type SelectOption } from "../ui/index.js";
import { crewColors, CREW_MEMBERS_CHANGED, type CrewBot, type CrewBotDraft, type CrewFolder, type CrewChannel, type CrewChannelDraft, type CrewResponder, type DesktopModel, type PromotionStatus } from "../../shared.js";
import { ModelPicker } from "../components/ModelPicker.js";
import { BotAvatar } from "./Avatar.js";
import { useT } from "./locales/use-locale.js";
import type { BotPreset, ShareApi } from "../../main/crew-features/share.js";
import { crewFeature, useCrewView } from "./view.js";
import { useCrewShell, type NewBotPreset } from "./shell.js";
import { STARTERS_FEATURE, type StartersApi } from "../../crew-starters.js";
import { RANDOM_NAMES } from "./gallery/random-names.js";

const share = crewFeature<ShareApi>("share");
import { botTemplates, nextFreeName, templateCategories } from "./gallery/templates.js";
import { categoryLabel, localTemplate } from "./gallery/template-text.js";
import { AvatarPicker } from "./settings-panel/AvatarPicker.js";
import { CLOUD_FEATURE_ID } from "../../cloud-types.js";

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

export function BotEditor({ bot, folder, preset, note, models, promotionStatus, defaultModel, close, saved }: {
  /** For a new bot: where its threads work (chosen from a place). */
  folder?: CrewFolder;
  /** For a new bot: a ready-made bot to start from (the gallery's Add). */
  preset?: NewBotPreset;
  /** One line under the fields about defaults that apply (a department's). */
  note?: string;
  bot: CrewBot | null; models: DesktopModel[]; promotionStatus: PromotionStatus; defaultModel: string;
  close: () => void; saved: (bot: CrewBot) => void;
}) {
  const t = useT();
  const shell = useCrewShell();
  const { roster } = useCrewView();
  // A new bot starts from the new bot defaults (Settings), then a ready-made bot's own fields.
  const defaults = shell.crewSettings?.botDefaults;
  const [draft, setDraft] = useState<CrewBotDraft>(bot
    ? { name: bot.name, role: bot.role, personality: bot.personality, model: bot.model, color: bot.color, avatar: bot.avatar }
    : { name: preset ? nextFreeName(preset.name, roster.bots) : "", role: preset?.role ?? "", personality: preset?.personality ?? "", model: defaultModel,
      color: preset?.color ?? defaults?.color ?? crewColors[roster.bots.length % crewColors.length]!,
      ...(folder || preset ? { settings: { ...(folder ? { folder } : {}), ...(preset ? { replyStyle: preset.replyStyle } : {}) } } : {}) });
  const [busy, setBusy] = useState(false);
  // One "Start from" list: the gallery's bots, then bots the person saved as templates (with their skills).
  const [template, setTemplate] = useState("");
  const [savedPresets, setSavedPresets] = useState<BotPreset[]>([]);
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
      let created: CrewBot;
      try { created = await window.desktop.crew.saveBot(bot?.id ?? null, draft); }
      catch (error) {
        if (bot) throw error;
        throw new Error(t("roster.create.failed", { problem: (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "") }));
      }
      // GP-43: the skills a saved preset brings are named in a toast once they are in place.
      const presetSkills = !bot && savedPreset?.skills.length ? await share.applyPreset(created.id, savedPreset.id) : 0;
      if (!bot && preset?.asks) await crewFeature<StartersApi>(STARTERS_FEATURE).setStarters(created.id, preset.asks);
      saved(created);
      // A new bot says how it asks before acting, which the new bot defaults may have set.
      if (!bot) shell.toast(t("roster.create.done", { name: created.name, level: t(`chatui.approvalLevel.${created.settings.approval.level}`) }));
      if (presetSkills > 0) shell.toast(t("sharing.preset.skillsAdded", { name: created.name, count: presetSkills }));
    } finally { setBusy(false); }
  }
  // Random name: a short name no bot in the crew uses yet.
  function randomName() {
    const taken = new Set(roster.bots.map((entry) => entry.name.toLowerCase()));
    const free = RANDOM_NAMES.filter((name) => !taken.has(name.toLowerCase()) && name !== draft.name);
    if (free.length) set({ name: free[Math.floor(Math.random() * free.length)]! });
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
    <div className="crew-field"><label htmlFor="crew-bot-name">{t("crew.editor.name")}</label>
      <div className="flex items-center gap-2">
        <input id="crew-bot-name" className="min-w-0 flex-1" value={draft.name} maxLength={40} required autoFocus onChange={(event) => set({ name: event.target.value })} placeholder={t("crew.editor.name")} />
        {!bot && <Button size="sm" onClick={randomName}>{t("roster.create.randomName")}</Button>}
      </div>
    </div>
    <label className="crew-field">{t("crew.editor.role")}<input value={draft.role} maxLength={80} onChange={(event) => set({ role: event.target.value })} placeholder={t("crew.editor.rolePlaceholder")} /></label>
    <label className="crew-field">{t("crew.editor.personality")}
      <textarea value={draft.personality} maxLength={4000} onChange={(event) => set({ personality: event.target.value })} placeholder={t("crew.editor.personalityPlaceholder")} />
    </label>
    <div className="crew-field crew-field-model">{t("crew.editor.model")}
      <ModelPicker models={models} promotionStatus={promotionStatus} value={draft.model} onChange={(model) => set({ model })} disabled={!models.length} />
      {noModels && <span className="crew-field-hint" role="status">{t("discovery.signInForModels")}</span>}
    </div>
    {note && <p className="crew-field-hint" role="note">{note}</p>}
  </CrewDialog>;
}

const responders = [
  { value: "lead", label: "crew.editor.responder.lead", hint: "crew.editor.responder.leadHint" },
  { value: "everyone", label: "crew.editor.responder.everyone", hint: "crew.editor.responder.everyoneHint" },
  { value: "mentioned", label: "crew.editor.responder.mentioned", hint: "crew.editor.responder.mentionedHint" },
  { value: "auto", label: "crew.editor.responder.auto", hint: "crew.editor.responder.autoHint" },
] as const;

const localBots = (bots: CrewBot[]) => bots.filter((bot) => !bot.extensions?.[CLOUD_FEATURE_ID]);

export function ChannelEditor({ channel, bots, close, saved }: {
  channel: CrewChannel | null; bots: CrewBot[]; close: () => void; saved: (channel: CrewChannel) => void;
}) {
  const t = useT();
  const [draft, setDraft] = useState<CrewChannelDraft & Required<Pick<CrewChannelDraft, "instructions" | "folder" | "responder">>>(channel
    ? { name: channel.name, leadId: channel.leadId, memberIds: [...channel.memberIds], instructions: channel.instructions, folder: channel.folder, responder: channel.responder }
    // A new channel starts with the local bots: a cloud bot cannot be in a channel (features/cloud).
    : { name: "", leadId: localBots(bots)[0]?.id ?? "", memberIds: localBots(bots).slice(1).map((bot) => bot.id), instructions: "", folder: { kind: "private" }, responder: "lead" });
  const [busy, setBusy] = useState(false);
  const [more, setMore] = useState(false);
  const [problem, setProblem] = useState("");
  // A new channel: the ticked bots (every bot at first), its name from them unless one is typed, and its lead one of them.
  const [picked, setPicked] = useState<string[]>(() => localBots(bots).map((bot) => bot.id));
  const autoName = bots.filter((bot) => picked.includes(bot.id)).map((bot) => bot.name).join(", ").slice(0, 60);
  const lead = picked.includes(draft.leadId) ? draft.leadId : picked[0] ?? "";
  const set = (change: Partial<typeof draft>) => setDraft((current) => ({ ...current, ...change }));
  // Who was in the channel when the editor opened: a save after someone else changed it is refused, never applied blind.
  const [expected, setExpected] = useState(() => channel ? { leadId: channel.leadId, memberIds: [...channel.memberIds] } : undefined);
  async function submit() {
    if (!channel && !picked.length) { setProblem(t("shell2.channel.pickOne")); return; }
    const next = channel ? { ...draft, memberIds: draft.memberIds.filter((id) => id !== draft.leadId), ...expected ? { expected } : {} }
      : { ...draft, name: draft.name.trim() || autoName, leadId: lead, memberIds: picked.filter((id) => id !== lead) };
    setBusy(true);
    try { saved(await window.desktop.crew.saveChannel(channel?.id ?? null, next)); }
    catch (error) {
      if (!channel || !(error as Error).message.includes(CREW_MEMBERS_CHANGED)) throw error;
      // Members the person did not touch show as they are now; picks they made stay. The next Save is checked against the channel as it is now.
      const now = (await window.desktop.crew.roster()).channels.find((entry) => entry.id === channel.id);
      if (now) {
        const untouched = expected && draft.leadId === expected.leadId && [...draft.memberIds].sort().join() === [...expected.memberIds].sort().join();
        if (untouched) set({ leadId: now.leadId, memberIds: [...now.memberIds] });
        setExpected({ leadId: now.leadId, memberIds: [...now.memberIds] });
      }
      throw new Error(t("teams.channel.membersChanged"));
    } finally { setBusy(false); }
  }
  async function chooseFolder() {
    const opened = await window.desktop.chooseWorkspace();
    if (opened) set({ folder: { kind: "project", path: opened.workspace } });
  }
  return <CrewDialog title={channel ? t("crew.editor.editNamed", { name: channel.name }) : t("crew.sidebar.newChannel")} action={channel ? t("common.save") : t("crew.editor.createChannel")} close={close} submit={submit} busy={busy} dirty={!!draft.name.trim() || !!draft.instructions.trim()}>
    {channel ? <>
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
    </> : <>
    {/* A new channel starts from who is in it: tick the bots, and the name follows them unless one is typed. */}
    <fieldset className="crew-field"><legend className="mb-1.5">{t("shell2.channel.who")}</legend>
      <div className="crew-members">{bots.map((bot) => <label key={bot.id}>
        <input type="checkbox" className="ui-check-box" checked={picked.includes(bot.id)}
          onChange={(event) => setPicked(event.target.checked ? [...picked, bot.id] : picked.filter((id) => id !== bot.id))} />
        <BotAvatar bot={bot} size={24} /><span>{bot.name}</span><span className="text-meta text-muted">{bot.role}</span>
      </label>)}</div>
    </fieldset>
    <label className="crew-field">{t("crew.editor.channelName")}<input value={draft.name} maxLength={60} onChange={(event) => set({ name: event.target.value })} placeholder={autoName || t("crew.editor.channelNamePlaceholder")} /></label>
    {picked.length > 1 && <div className="crew-field">{t("crew.editor.lead")}
      <Select label={t("crew.editor.lead")} value={lead} onChange={(leadId) => set({ leadId })}
        options={bots.filter((bot) => picked.includes(bot.id)).map((bot) => ({ value: bot.id, label: bot.name, ...(bot.role ? { hint: bot.role } : {}) }))} />
    </div>}
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    </>}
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
