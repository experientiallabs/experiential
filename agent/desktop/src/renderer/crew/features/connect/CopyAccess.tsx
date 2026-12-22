/** D-014: gives other bots the same access one bot has to a connected app (its accounts and "Always allow" tools). */
import { useState } from "react";
import type { CrewBot } from "../../../../shared.js";
import type { AccessCopy, ConnectApi } from "../../../../main/crew-features/connect.js";
import { Button, Checkbox, Dialog } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { crewFeature } from "../../view.js";

const api = crewFeature<ConnectApi>("connect");
const messageOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

export function CopyAccess({ bot, bots, connector, close, done }: { bot: CrewBot; bots: readonly CrewBot[]; connector: { id: string; name: string }; close: () => void; done: () => void }) {
  const t = useT();
  const others = bots.filter((entry) => entry.id !== bot.id && !entry.hidden);
  const [picked, setPicked] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [results, setResults] = useState<AccessCopy[] | null>(null);
  const nameOf = (id: string) => bots.find((entry) => entry.id === id)?.name ?? id;
  async function copy() {
    if (!picked.length || busy) return;
    setBusy(true); setProblem("");
    try { setResults(await api.copyAccess(bot.id, connector.id, picked)); done(); }
    catch (error) { setProblem(messageOf(error)); } finally { setBusy(false); }
  }
  const line = (entry: AccessCopy) => entry.result === "copied" ? t(entry.tools ? "sharing.copyAccess.copiedTools" : "sharing.copyAccess.copied", { bot: nameOf(entry.botId), count: entry.tools })
    : entry.result === "busy" ? t("sharing.copyAccess.busy", { bot: nameOf(entry.botId) }) : t("sharing.copyAccess.missing");
  return <Dialog title={t("sharing.copyAccess.title", { app: connector.name })} onClose={close} onSubmit={() => void (results ? close() : copy())}
    footer={results ? <Button type="submit" variant="primary">{t("sharing.copyAccess.done")}</Button>
      : <><Button onClick={close}>{t("common.cancel")}</Button><Button type="submit" variant="primary" disabled={busy || !picked.length}>{t("sharing.copyAccess.copy")}</Button></>}>
    {results ? <ul aria-label={t("sharing.copyAccess.results")} className="flex flex-col gap-1 text-[13px]">{results.map((entry) => <li key={entry.botId}>{line(entry)}</li>)}</ul>
      : <div className="flex flex-col gap-2">
        <p className="text-xs text-muted">{t("sharing.copyAccess.lede", { bot: bot.name, app: connector.name })}</p>
        {others.map((entry) => <Checkbox key={entry.id} label={entry.name} checked={picked.includes(entry.id)}
          onChange={(event) => setPicked((current) => event.target.checked ? [...current, entry.id] : current.filter((id) => id !== entry.id))} />)}
      </div>}
    {problem && <p role="alert" className="mt-2 text-xs text-danger">{problem}</p>}
  </Dialog>;
}
