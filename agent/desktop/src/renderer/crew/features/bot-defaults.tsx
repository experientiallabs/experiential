import { useId, useState } from "react";
import { crewColors, crewEfforts, type CrewBot, type CrewBotDefaults, type CrewColor, type CrewEffort } from "../../../shared.js";
import { APPROVAL_LEVELS, type ApprovalLevel } from "../../../crew-chat-cards-types.js";
import { Button, Select, SettingsRow, SettingsSection as SettingsGroup } from "../../ui/index.js";
import { emptyStates } from "../slots/empty.js";
import { useModelName } from "../../components/ModelPicker.js";
import { settingsSections } from "../slots/settings.js";
import type { CrewView } from "../slots/types.js";
import { useCrewShell } from "../shell.js";
import { t, useT } from "../locales/use-locale.js";

const message = (error: unknown) => String((error as Error)?.message ?? error).replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/**
 * Settings > New bot defaults: what a new bot starts with when the editor, a starter, a template or
 * a caller leaves it unset (its model, effort, color and approval). Each change saves at once; Full
 * access asks first, as it does on a bot.
 */
function BotDefaultsSettings({ view }: { view: CrewView }) {
  const t = useT();
  const shell = useCrewShell();
  const modelName = useModelName();
  const ids = { model: useId(), effort: useId(), color: useId(), approval: useId(), allowlist: useId() };
  const [problem, setProblem] = useState("");
  const defaults = shell.crewSettings?.botDefaults;
  const [allowlist, setAllowlist] = useState<string | null>(null);
  if (!defaults) return null;
  async function save(change: Partial<CrewBotDefaults>) {
    setProblem("");
    try { await window.desktop.crew.saveCrewSettings({ botDefaults: { ...defaults!, ...change } }); await shell.refreshSettings(); }
    catch (error) { setProblem(message(error)); }
  }
  async function setLevel(level: ApprovalLevel | "") {
    if (level === "full" && !await view.confirm({ title: t("chatui.approvalLevel.confirm"), body: t("chatui.approvalLevel.fullHint"), action: t("chatui.approvalLevel.turnOn"), danger: true })) return;
    await save({ approval: level ? { level, allowlist: defaults!.approval?.allowlist ?? [] } : null });
  }
  const models = view.state.models;
  return <>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <SettingsGroup>
      <SettingsRow title={t("crew.editor.model")} controlId={ids.model}>
        <Select<string> id={ids.model} label={t("crew.editor.model")} value={defaults.model ?? ""} onChange={(model) => void save({ model: model || null })}
          options={[{ value: "", label: t("roster.defaults.appDefault") }, ...models.map((entry) => ({ value: entry.id, label: modelName(entry.id) })),
            ...defaults.model && !models.some((entry) => entry.id === defaults.model) ? [{ value: defaults.model, label: modelName(defaults.model) }] : []]} />
      </SettingsRow>
      <SettingsRow title={t("shellui.settings.row.reasoningEffort")} controlId={ids.effort}>
        <Select<CrewEffort | ""> id={ids.effort} label={t("shellui.settings.row.reasoningEffort")} value={defaults.reasoningEffort ?? ""} onChange={(effort) => void save({ reasoningEffort: effort || null })}
          options={[{ value: "", label: t("shellui.effort.auto") }, ...crewEfforts.map((effort) => ({ value: effort, label: t(`shellui.effort.${effort}`) }))]} />
      </SettingsRow>
      <SettingsRow title={t("roster.defaults.color")} controlId={ids.color}>
        <Select<CrewColor | ""> id={ids.color} label={t("roster.defaults.color")} value={defaults.color ?? ""} onChange={(color) => void save({ color: color || null })}
          options={[{ value: "", label: t("roster.defaults.colorEach") }, ...crewColors.map((color) => ({ value: color, label: t(`shellui.look.color.${color}`) }))]} />
      </SettingsRow>
      <SettingsRow title={t("chatui.approvalLevel.label")} description={defaults.approval ? t(`chatui.approvalLevel.${defaults.approval.level}Hint`) : undefined} controlId={ids.approval}>
        <Select<ApprovalLevel | ""> id={ids.approval} label={t("chatui.approvalLevel.label")} value={defaults.approval?.level ?? ""} onChange={(level) => void setLevel(level)}
          options={[{ value: "", label: t("roster.defaults.appDefaultApproval") }, ...APPROVAL_LEVELS.map((level) => ({ value: level, label: t(`chatui.approvalLevel.${level}`) }))]} />
      </SettingsRow>
      {/* Commands a new bot runs without asking: one per line, saved when the field is left. */}
      {defaults.approval && defaults.approval.level !== "full" && <SettingsRow title={t("chatui.approvalLevel.allowlist")} controlId={ids.allowlist} stack>
        <textarea id={ids.allowlist} className="crew-defaults-allowlist" rows={3} value={allowlist ?? defaults.approval.allowlist.join("\n")}
          onChange={(event) => setAllowlist(event.target.value)}
          onBlur={() => { if (allowlist === null) return; const lines = allowlist.split("\n").map((line) => line.trim()).filter(Boolean); setAllowlist(null); void save({ approval: { ...defaults.approval!, allowlist: lines } }); }} />
      </SettingsRow>}
    </SettingsGroup>
  </>;
}

// Beside Settings > Bots (pause), the defaults every new bot starts from.
settingsSections.register({ id: "bot-defaults", order: 16, get label() { return t("roster.defaults.section"); },
  rows: () => [t("roster.defaults.section"), t("crew.editor.model"), t("chatui.approvalLevel.label")], render: (view) => <BotDefaultsSettings view={view} /> });

/** R-035: under a new bot's empty chat, while it has no role and no instructions, a way to set it up with its help. */
function SetupCard({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const shell = useCrewShell();
  if (bot.role.trim() || bot.personality.trim()) return null;
  const busy = view.activity({ kind: "bot", id: bot.id }).working;
  return <section className="crew-setup-card" aria-label={t("roster.setupCard.title", { name: bot.name })}>
    <h3>{t("roster.setupCard.title", { name: bot.name })}</h3>
    <p>{t("shellui.overview.setupHint")}</p>
    <div className="crew-setup-card-actions">
      <Button size="sm" variant="primary" disabled={busy} onClick={() => void shell.run(() => window.desktop.crew.send({ kind: "bot", id: bot.id }, t("shellui.overview.setupMessage")))}>{t("roster.overview.setupWith")}</Button>
      <Button size="sm" onClick={() => shell.openSettings(bot.id)}>{t("shellui.panel.settings")}</Button>
    </div>
  </section>;
}
emptyStates.register({ id: "bot-setup", order: 5, appliesTo: ["bot"], render: ({ bot, view }) => bot ? <SetupCard bot={bot} view={view} /> : null });
