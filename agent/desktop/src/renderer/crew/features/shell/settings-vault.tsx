import { useEffect, useState } from "react";
import { Checkbox, RadioGroup, Segmented, Select } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { problemOf, shell } from "./api.js";

/** What the one Vault list shows: everything, only website logins, or only keys (secrets). */
export type VaultShow = "all" | "logins" | "keys";
export interface VaultFilter { query: string; show: VaultShow }
/** Whether a row's words match the search (every word, any order, ignoring case). */
export function vaultMatches(query: string, ...texts: Array<string | null | undefined>): boolean {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const text = texts.filter(Boolean).join(" ").toLowerCase();
  return words.every((word) => text.includes(word));
}

/** The search field and the All / Logins / Keys filter above the Vault's lists. */
export function VaultSearch({ value, onChange }: { value: VaultFilter; onChange(next: VaultFilter): void }) {
  const t = useT();
  return <div className="crew-vault-search">
    <input type="search" aria-label={t("shell2.vault.search")} placeholder={t("shell2.vault.search")} value={value.query} onChange={(event) => onChange({ ...value, query: event.target.value })} />
    <Segmented label={t("shell2.vault.show")} value={value.show} onChange={(show) => onChange({ ...value, show })}
      options={[{ value: "all", label: t("shell2.vault.all") }, { value: "logins", label: t("shell2.vault.logins") }, { value: "keys", label: t("shell2.vault.keys") }]} />
  </div>;
}

/** Which bots may use a login: every bot, only the ticked ones, or none. */
export function LoginBots({ view, value, onChange }: { view: CrewView; value: "all" | string[]; onChange(next: "all" | string[]): void }) {
  const t = useT();
  const [some, setSome] = useState(value !== "all" && value.length > 0);
  const choice = value === "all" ? "all" : some ? "some" : "none";
  return <div className="crew-shell-field"><span>{t("shell2.vault.who")}</span>
    <RadioGroup label={t("shell2.vault.who")} value={choice} onChange={(next) => { setSome(next === "some"); onChange(next === "all" ? "all" : []); }}
      options={[{ value: "all", label: t("secrets.everyBot") }, { value: "some", label: t("secrets.someBots") }, { value: "none", label: t("shell2.vault.noBots") }]} />
    {choice === "some" && <div className="crew-shell-bot-picks">{view.roster.bots.map((bot) => <Checkbox key={bot.id} label={bot.name}
      checked={value !== "all" && value.includes(bot.id)} onChange={(event) => onChange(event.target.checked ? [...value === "all" ? [] : value, bot.id] : value === "all" ? [] : value.filter((id) => id !== bot.id))} />)}</div>}
  </div>;
}

/**
 * Pick a 1Password reference from lists instead of typing it: the vault, then an item of it, then
 * one of its fields (names only, read with the person's own `op`). Choosing the field writes the
 * reference (`op://Vault/Item/field`).
 */
export function OnePasswordPicker({ onPick }: { onPick(ref: string): void }) {
  const t = useT();
  const [vaults, setVaults] = useState<string[] | null>(null);
  const [items, setItems] = useState<string[] | null>(null);
  const [fields, setFields] = useState<string[] | null>(null);
  const [vault, setVault] = useState<string | null>(null);
  const [item, setItem] = useState<string | null>(null);
  const [problem, setProblem] = useState("");
  const fail = (error: unknown) => setProblem(problemOf(error));
  useEffect(() => { void shell.listOnePassword().then(setVaults, fail); }, []);
  const pickVault = (next: string) => { setVault(next); setItem(null); setItems(null); setFields(null); setProblem(""); void shell.listOnePassword(next).then(setItems, fail); };
  const pickItem = (next: string) => { setItem(next); setFields(null); setProblem(""); void shell.listOnePassword(vault!, next).then(setFields, fail); };
  const options = (list: string[] | null) => (list ?? []).map((name) => ({ value: name, label: name }));
  return <div className="crew-op-picker" role="group" aria-label={t("shell2.op.pick")}>
    <Select label={t("shell2.op.vault")} value={vault} placeholder={vaults ? t("shell2.op.vault") : t("shell2.op.loading")} options={options(vaults)} onChange={pickVault} />
    <Select label={t("shell2.op.item")} value={item} placeholder={t("shell2.op.item")} options={options(items)} onChange={pickItem} disabled={!items} />
    <Select label={t("shell2.op.field")} value={null} placeholder={t("shell2.op.field")} options={options(fields)} onChange={(field) => onPick(`op://${vault}/${item}/${field}`)} disabled={!fields} />
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
  </div>;
}
