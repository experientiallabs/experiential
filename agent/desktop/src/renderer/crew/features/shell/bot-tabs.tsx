import { useEffect, useState } from "react";
import type { CrewBot, CrewBotChange } from "../../../../shared.js";
import type { LoginInfo, SecretInfo } from "../../../../main/crew-features/shell/index.js";
import { openSettings } from "../../../components/SettingsDialog.js";
import { Button, EmptyState } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { formatTime, problemOf, shell, SHELL } from "./api.js";

type T = ReturnType<typeof useT>;
/** A History row's words: "{time} · {who}[ via {how}] · {what}". The person in the app reads "You". */
export function historyLine(t: T, change: CrewBotChange, botName: (id: string) => string): string {
  const who = !change.by || change.by === "you" ? t("roster.history.you") : botName(change.by);
  const actor = change.via && change.via !== "app" ? t("roster.history.via", { who, how: t(`roster.history.via.${change.via}`) }) : who;
  return [formatTime(change.at), actor, t(`roster.history.field.${change.field}`)].join(" · ");
}

/** A bot's History tab: every change to its instructions, profile, model and settings, who made it, and Undo where it can. */
export function BotHistoryTab({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const [changes, setChanges] = useState<CrewBotChange[] | null>(null);
  const [problem, setProblem] = useState("");
  const key = `${bot.model}|${bot.personality}|${bot.role}|${bot.name}|${JSON.stringify(bot.settings)}`;
  useEffect(() => { void window.desktop.crew.botHistory(bot.id).then(setChanges, (error) => setProblem(problemOf(error))); }, [bot.id, key]);
  const botName = (id: string) => view.roster.bots.find((entry) => entry.id === id)?.name ?? t("shell.removedBot");
  async function undo(change: CrewBotChange) {
    setProblem("");
    try {
      const soul = change.field === "instructions" ? await window.desktop.crew.soul(bot.id) : null;
      await window.desktop.crew.undoChange(bot.id, change.id, soul?.revision ?? "");
    } catch (error) { setProblem(problemOf(error)); }
  }
  if (changes === null) return problem ? <p role="alert" className="connector-problem">{problem}</p> : null;
  return <div className="crew-shell-tab">
    {changes.length === 0 ? <EmptyState>{t("roster.history.none")}</EmptyState>
      : <ul className="crew-history-rows" aria-label={t("roster.history.tab")}>{changes.map((change) => <li key={change.id}>
        <span className="min-w-0 flex-1" title={change.summary}>{historyLine(t, change, botName)}</span>
        {change.undoable && <Button size="sm" variant="ghost" aria-label={t("roster.history.undo", { when: formatTime(change.at) })} onClick={() => void undo(change)}>{t("shellui.toast.undo")}</Button>}
      </li>)}</ul>}
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
  </div>;
}

/** A bot's Vault tab: the secrets it may use and the logins its browser may fill; values never show. */
export function BotVaultTab({ bot }: { bot: CrewBot }) {
  const t = useT();
  const [secrets, setSecrets] = useState<SecretInfo[] | null>(null);
  const [logins, setLogins] = useState<LoginInfo[]>([]);
  const load = () => {
    void shell.secrets().then((all) => setSecrets(all.filter((secret) => secret.bots === "all" || secret.bots.includes(bot.id))), () => setSecrets([]));
    void shell.logins().then(setLogins, () => setLogins([]));
  };
  useEffect(load, [bot.id]);
  useCrewFeatureEvent(SHELL, "changed", load);
  if (secrets === null) return null;
  return <div className="crew-shell-tab">
    {secrets.length === 0 && logins.length === 0 ? <EmptyState>{t("roster.vault.none")}</EmptyState> : <>
      {secrets.length > 0 && <section aria-label={t("roster.vault.secrets")}>
        <h3>{t("roster.vault.secrets")}</h3>
        <ul className="crew-history-rows">{secrets.map((secret) => <li key={secret.name}>
          <code>{secret.name}</code>
          <span className="crew-shell-hint min-w-0 flex-1 truncate">{secret.bots === "all" ? t("roster.vault.everyBot") : t("roster.vault.onlySome")}</span>
        </li>)}</ul>
      </section>}
      {logins.length > 0 && <section aria-label={t("roster.vault.logins")}>
        <h3>{t("roster.vault.logins")}</h3>
        <ul className="crew-history-rows">{logins.map((login) => <li key={login.id}>
          <span className="min-w-0 flex-1 truncate">{login.host}</span>
          {login.username && <span className="crew-shell-hint truncate">{login.username}</span>}
        </li>)}</ul>
      </section>}
    </>}
    <button type="button" className="crew-settings-link self-start" onClick={() => openSettings("crew-secrets")}>{t("roster.vault.manage")}</button>
  </div>;
}
