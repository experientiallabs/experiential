import { useEffect, useState, type FormEvent } from "react";
import type { SecretInfo } from "../../../../main/crew-features/shell/index.js";
import { SettingsGroup, SettingsRow } from "../../../components/SettingsSections.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { formatTime, problemOf, shell } from "./api.js";

const NAME = /^[A-Z][A-Z0-9_]{0,63}$/;

/** Add or change one secret. Its value is write-only: the form never shows a saved value. */
function SecretForm({ view, editing, done }: { view: CrewView; editing: SecretInfo | null; done: () => void }) {
  const t = useT();
  const [name, setName] = useState(editing?.name ?? "");
  const [value, setValue] = useState("");
  const [description, setDescription] = useState(editing?.description ?? "");
  const [bots, setBots] = useState<"all" | string[]>(editing?.bots ?? "all");
  const [problem, setProblem] = useState("");
  const [saving, setSaving] = useState(false);
  async function submit(event: FormEvent) {
    event.preventDefault();
    setProblem("");
    if (!NAME.test(name)) { setProblem(t("secrets.nameRule")); return; }
    setSaving(true);
    try { await shell.saveSecret({ name, description, bots, ...(value ? { value } : {}) }); done(); }
    catch (error) { setProblem(problemOf(error)); }
    finally { setSaving(false); }
  }
  return <form className="crew-shell-form" aria-label={editing ? t("secrets.editTitle", { name: editing.name }) : t("secrets.addTitle")} onSubmit={(event) => void submit(event)}>
    <label className="crew-field">{t("secrets.name")}
      <input value={name} readOnly={!!editing} autoFocus={!editing} spellCheck={false} placeholder="GITHUB_TOKEN" maxLength={64} onChange={(event) => setName(event.target.value.toUpperCase().replace(/[^A-Z0-9_]/g, "_"))} />
    </label>
    <label className="crew-field">{t("secrets.value")}
      <input type="password" autoComplete="off" spellCheck={false} value={value} autoFocus={!!editing} required={!editing} placeholder={editing ? t("secrets.keepValue") : ""} onChange={(event) => setValue(event.target.value)} />
    </label>
    <label className="crew-field">{t("secrets.description")}
      <input value={description} maxLength={200} placeholder={t("secrets.descriptionHint")} onChange={(event) => setDescription(event.target.value)} />
    </label>
    <fieldset className="crew-field"><legend className="mb-1.5">{t("secrets.who")}</legend>
      <label className="crew-shell-check"><input type="radio" name="secret-bots" checked={bots === "all"} onChange={() => setBots("all")} />{t("secrets.everyBot")}</label>
      <label className="crew-shell-check"><input type="radio" name="secret-bots" checked={bots !== "all"} onChange={() => setBots([])} />{t("secrets.someBots")}</label>
      {bots !== "all" && <div className="crew-shell-bot-picks">{view.roster.bots.map((bot) => <label key={bot.id} className="crew-shell-check">
        <input type="checkbox" checked={bots.includes(bot.id)} onChange={(event) => setBots(event.target.checked ? [...bots, bot.id] : bots.filter((id) => id !== bot.id))} />{bot.name}
      </label>)}</div>}
    </fieldset>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <div className="flex gap-2">
      <button type="submit" className="button primary" disabled={saving}>{t("secrets.save")}</button>
      <button type="button" className="button" onClick={done}>{t("common.cancel")}</button>
    </div>
  </form>;
}

export function SecretsSettings({ view }: { view: CrewView }) {
  const t = useT();
  const [secrets, setSecrets] = useState<SecretInfo[] | null>(null);
  const [editing, setEditing] = useState<SecretInfo | "new" | null>(null);
  const [problem, setProblem] = useState("");
  const [note, setNote] = useState("");
  const load = () => void shell.secrets().then(setSecrets, (error) => setProblem(problemOf(error)));
  useEffect(load, []);
  const who = (secret: SecretInfo) => secret.bots === "all" ? t("secrets.everyBot")
    : secret.bots.length === 0 ? t("secrets.noBot") : secret.bots.map((id) => view.roster.bots.find((bot) => bot.id === id)?.name).filter(Boolean).join(", ");
  return <>
    <SettingsGroup>
      <SettingsRow title={t("secrets.title")} description={t("secrets.hint")}>
        <button type="button" className="button" onClick={() => void shell.importEnv().then((count) => { if (count !== null) { setNote(t("secrets.imported", { count })); load(); } }, (error) => setProblem(problemOf(error)))}>{t("secrets.import")}</button>
        <button type="button" className="button" onClick={() => { setEditing("new"); setNote(""); }}>{t("secrets.add")}</button>
      </SettingsRow>
    </SettingsGroup>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    {note && <p role="status" className="settings-lede">{note}</p>}
    {editing && <SecretForm view={view} editing={editing === "new" ? null : editing} done={() => { setEditing(null); load(); }} />}
    {secrets && (secrets.length === 0 ? !editing && <p className="settings-empty">{t("secrets.none")}</p>
      : <ul className="crew-shell-list" aria-label={t("secrets.title")}>{secrets.map((secret) => <li key={secret.name} className="crew-shell-secret">
        <div className="min-w-0 flex-1">
          <strong>{secret.name}</strong>
          <p>{[secret.description, who(secret), secret.usedAt ? t("secrets.lastUsed", { when: formatTime(secret.usedAt) }) : t("secrets.unused")].filter(Boolean).join(" · ")}</p>
        </div>
        <button type="button" className="crew-shell-link" onClick={() => setEditing(secret)}>{t("common.edit")}</button>
        <button type="button" className="crew-shell-link settings-delete" onClick={() => void shell.removeSecret(secret.name).then(load, (error) => setProblem(problemOf(error)))}>{t("common.remove")}</button>
      </li>)}</ul>)}
  </>;
}
