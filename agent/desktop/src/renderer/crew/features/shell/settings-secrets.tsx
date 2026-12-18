import { useEffect, useState, type FormEvent } from "react";
import type { SecretInfo } from "../../../../main/crew-features/shell/index.js";
import type { ManagerStatus, SecretSource } from "../../../../main/crew-features/shell/password-managers.js";
import { SettingsGroup, SettingsRow } from "../../../components/SettingsSections.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { formatTime, problemOf, shell } from "./api.js";
import { LoginsSettings } from "./settings-logins.js";

const NAME = /^[A-Z][A-Z0-9_]{0,63}$/;
const OP_REF = /^op:\/\/[^/\u0000-\u001f]+\/[^/\u0000-\u001f]+(\/[^/\u0000-\u001f]+){1,2}(\?attribute=[a-z]+)?$/;
type SourceKind = SecretSource["kind"];
const MANAGER_OF: Record<Exclude<SourceKind, "stored">, ManagerStatus["id"]> = { "1password": "op", bitwarden: "bw" };

/** The person's password managers, read again when the page opens and after each action. */
function useManagers(): { managers: ManagerStatus[] | null; reload: () => void } {
  const [managers, setManagers] = useState<ManagerStatus[] | null>(null);
  const reload = () => void shell.passwordManagers().then(setManagers, () => setManagers([]));
  useEffect(reload, []);
  return { managers, reload };
}

/** One manager's state in a row: how to install, how to sign in, unlock or lock. */
function ManagerRow({ status, reload }: { status: ManagerStatus; reload: () => void }) {
  const t = useT();
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const op = status.id === "op";
  const vars = { version: status.version ?? "", time: status.unlockedUntil ? formatTime(status.unlockedUntil) : "" };
  const description = status.state === "missing" ? t(op ? "pm.missingOp" : "pm.missingBw")
    : status.state === "signedOut" ? t(op ? "pm.signedOutOp" : "pm.signedOutBw", vars)
    : status.state === "locked" ? t("pm.lockedBw", vars)
    : t(op ? "pm.readyOp" : "pm.readyBw", vars);
  async function act(action: () => Promise<unknown>) {
    setBusy(true); setProblem("");
    try { await action(); setPassword(""); reload(); }
    catch (error) { setProblem(problemOf(error)); }
    finally { setBusy(false); }
  }
  return <SettingsRow title={t(op ? "pm.onePassword" : "pm.bitwarden")} description={<>
    <span data-state={status.state}>{description}</span>
    {problem && <span role="alert" className="block mt-1 text-[var(--color-danger)]">{problem}</span>}
  </>}>
    {status.state === "locked" && <form className="flex items-center gap-2" onSubmit={(event) => { event.preventDefault(); if (password) void act(() => shell.unlockBitwarden(password)); }}>
      <input type="password" autoComplete="off" aria-label={t("pm.masterPassword")} placeholder={t("pm.masterPasswordShort")} value={password} onChange={(event) => setPassword(event.target.value)}
        className="w-44 rounded-[6px] border border-[var(--color-line-strong)] bg-[var(--color-surface)] px-2.5 py-1.5 text-[12px] text-[var(--color-ink)] focus-visible:outline-2 focus-visible:outline-[var(--color-accent)]" />
      <button type="submit" className="button" disabled={busy || !password}>{t("pm.unlock")}</button>
    </form>}
    {status.state === "ready" && !op && <button type="button" className="button" disabled={busy} onClick={() => void act(() => shell.lockBitwarden())}>{t("pm.lock")}</button>}
    {(status.state === "missing" || status.state === "signedOut") && <button type="button" className="button" disabled={busy} onClick={() => void act(async () => {})}>{t("pm.check")}</button>}
  </SettingsRow>;
}

/** Where a secret's value comes from: a segmented choice; a manager without its tool is disabled with the reason below. */
function SourcePicker({ value, onChange, managers }: { value: SourceKind; onChange: (kind: SourceKind) => void; managers: ManagerStatus[] | null }) {
  const t = useT();
  const missing = (kind: SourceKind) => kind !== "stored" && kind !== value && managers?.find((entry) => entry.id === MANAGER_OF[kind])?.state === "missing";
  const options: Array<{ kind: SourceKind; label: string }> = [{ kind: "stored", label: t("pm.stored") }, { kind: "1password", label: t("pm.onePassword") }, { kind: "bitwarden", label: t("pm.bitwarden") }];
  const off = options.filter((option) => missing(option.kind)).map((option) => option.kind);
  const reason = off.length === 2 ? t("pm.bothUnavailable") : off[0] === "1password" ? t("pm.opUnavailable") : off[0] === "bitwarden" ? t("pm.bwUnavailable") : "";
  return <fieldset className="crew-field"><legend className="mb-1.5">{t("pm.source")}</legend>
    <div role="radiogroup" aria-label={t("pm.source")} className="inline-flex w-fit gap-0.5 rounded-[6px] bg-[var(--color-surface-subtle)] p-0.5">
      {options.map((option) => <label key={option.kind} className="cursor-pointer rounded-[6px] px-3 py-1 text-[12px] font-medium text-[var(--color-muted)] has-[:checked]:bg-[var(--color-surface)] has-[:checked]:text-[var(--color-ink)] has-[:checked]:shadow-sm has-[:disabled]:cursor-not-allowed has-[:disabled]:opacity-50 has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-[var(--color-accent)]">
        <input type="radio" name="secret-source" className="sr-only" checked={value === option.kind} disabled={missing(option.kind)} onChange={() => onChange(option.kind)} />{option.label}
      </label>)}
    </div>
    {reason && <span className="crew-field-hint">{reason}</span>}
  </fieldset>;
}

/** Add or change one secret. Its value is write-only: the form never shows a saved value. */
function SecretForm({ view, editing, managers, done }: { view: CrewView; editing: SecretInfo | null; managers: ManagerStatus[] | null; done: () => void }) {
  const t = useT();
  const [name, setName] = useState(editing?.name ?? "");
  const current = editing?.source ?? { kind: "stored" as const };
  const [kind, setKind] = useState<SourceKind>(current.kind);
  const [ref, setRef] = useState(current.kind === "1password" ? current.ref : "");
  const [item, setItem] = useState(current.kind === "bitwarden" ? current.item : "");
  const [field, setField] = useState(current.kind === "bitwarden" ? current.field : "password");
  const [value, setValue] = useState("");
  const [description, setDescription] = useState(editing?.description ?? "");
  const [bots, setBots] = useState<"all" | string[]>(editing?.bots ?? "all");
  const [problem, setProblem] = useState("");
  const [saving, setSaving] = useState(false);
  async function submit(event: FormEvent) {
    event.preventDefault();
    setProblem("");
    if (!NAME.test(name)) { setProblem(t("secrets.nameRule")); return; }
    if (kind === "1password" && !OP_REF.test(ref.trim())) { setProblem(t("pm.referenceRule")); return; }
    if (kind === "bitwarden" && !item.trim()) { setProblem(t("pm.itemRule")); return; }
    const source: SecretSource = kind === "1password" ? { kind, ref: ref.trim() } : kind === "bitwarden" ? { kind, item: item.trim(), field: field.trim() || "password" } : { kind: "stored" };
    setSaving(true);
    try { await shell.saveSecret({ name, description, bots, source, ...(kind === "stored" && value ? { value } : {}) }); done(); }
    catch (error) { setProblem(problemOf(error)); }
    finally { setSaving(false); }
  }
  return <form className="crew-shell-form" aria-label={editing ? t("secrets.editTitle", { name: editing.name }) : t("secrets.addTitle")} onSubmit={(event) => void submit(event)}>
    <label className="crew-field">{t("secrets.name")}
      <input value={name} readOnly={!!editing} autoFocus={!editing} spellCheck={false} placeholder="GITHUB_TOKEN" maxLength={64} onChange={(event) => setName(event.target.value.toUpperCase().replace(/[^A-Z0-9_]/g, "_"))} />
    </label>
    <SourcePicker value={kind} onChange={setKind} managers={managers} />
    {kind === "stored" && <label className="crew-field">{t("secrets.value")}
      <input type="password" autoComplete="off" spellCheck={false} value={value} autoFocus={!!editing} required={current.kind !== "stored" || !editing} placeholder={editing && current.kind === "stored" ? t("secrets.keepValue") : ""} onChange={(event) => setValue(event.target.value)} />
    </label>}
    {kind === "1password" && <label className="crew-field">{t("pm.reference")}
      <input value={ref} spellCheck={false} maxLength={500} placeholder={t("pm.referencePlaceholder")} onChange={(event) => setRef(event.target.value)} />
      <span className="crew-field-hint">{t("pm.referenceHint")} {t("pm.readAtUse")}</span>
    </label>}
    {kind === "bitwarden" && <div className="flex flex-col gap-1.5">
      <div className="grid grid-cols-[2fr_1fr] gap-3">
        <label className="crew-field">{t("pm.item")}
          <input value={item} spellCheck={false} maxLength={200} placeholder={t("pm.itemPlaceholder")} onChange={(event) => setItem(event.target.value)} />
        </label>
        <label className="crew-field">{t("pm.field")}
          <input value={field} spellCheck={false} maxLength={100} placeholder={t("pm.fieldPlaceholder")} onChange={(event) => setField(event.target.value)} />
        </label>
      </div>
      <span className="crew-field-hint text-[12px]">{t("pm.readAtUse")}</span>
    </div>}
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
  const { managers, reload: reloadManagers } = useManagers();
  const sourceOf = (secret: SecretInfo) => secret.source?.kind === "1password" ? t("pm.onePassword") : secret.source?.kind === "bitwarden" ? t("pm.bitwarden") : t("pm.storedShort");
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
    {editing && <SecretForm view={view} managers={managers} editing={editing === "new" ? null : editing} done={() => { setEditing(null); load(); }} />}
    {secrets && (secrets.length === 0 ? !editing && <p className="settings-empty">{t("secrets.none")}</p>
      : <ul className="crew-shell-list" aria-label={t("secrets.title")}>{secrets.map((secret) => <li key={secret.name} className="crew-shell-secret">
        <div className="min-w-0 flex-1">
          <strong>{secret.name}</strong>
          <p>{[secret.description, sourceOf(secret), who(secret), secret.usedAt ? t("secrets.lastUsed", { when: formatTime(secret.usedAt) }) : t("secrets.unused")].filter(Boolean).join(" · ")}</p>
        </div>
        <button type="button" className="crew-shell-link" onClick={() => setEditing(secret)}>{t("common.edit")}</button>
        <button type="button" className="crew-shell-link settings-delete" onClick={() => void shell.removeSecret(secret.name).then(load, (error) => setProblem(problemOf(error)))}>{t("common.remove")}</button>
      </li>)}</ul>)}
    <LoginsSettings />
    <SettingsGroup title={t("pm.title")}>
      {managers === null ? <SettingsRow title={t("pm.checking")} /> : managers.map((status) => <ManagerRow key={status.id} status={status} reload={reloadManagers} />)}
    </SettingsGroup>
  </>;
}
