import { useState } from "react";
import { ConnectorMark, useConnectors } from "../../../components/Connectors.js";
import type { CrewBot } from "../../../../shared.js";
import { BotAvatar } from "../../Avatar.js";
import type { CrewView } from "../../slots/types.js";
import { messageOf, Problem, ShareDialog } from "./ShareDialog.js";
import { openConnectorSettings } from "./store.js";

/**
 * The connector directory from the bots' side: each connected app and which bots may use it,
 * changed in one place. A bot's own profile has the same switches.
 */
export function AppsDialog({ view, focus, close }: { view: CrewView; focus?: string; close: () => void }) {
  const { rows, problem: loadProblem } = useConnectors();
  const [open, setOpen] = useState<string | null>(focus ?? null);
  const [problem, setProblem] = useState("");
  // Choices made here show at once; the app state catches up after the save.
  const [made, setMade] = useState<Record<string, string[]>>({});
  const chosen = (bot: CrewBot) => made[bot.id] ?? view.state.conversations.find((conversation) => conversation.id === bot.conversationId)?.connectors?.map((entry) => entry.id) ?? [];
  const connected = rows.filter((row) => row.connectionId);
  const others = rows.filter((row) => !row.connectionId);
  async function toggle(bot: CrewBot, id: string, on: boolean) {
    setProblem("");
    const before = chosen(bot);
    const next = on ? [...before.filter((entry) => entry !== id), id] : before.filter((entry) => entry !== id);
    setMade((current) => ({ ...current, [bot.id]: next }));
    try { const saved = await window.desktop.crew.setConnectors(bot.id, next); setMade((current) => ({ ...current, [bot.id]: saved.connectors?.map((entry) => entry.id) ?? [] })); await view.refresh(); }
    catch (error) { setMade((current) => ({ ...current, [bot.id]: before })); setProblem(messageOf(error)); }
  }
  return <ShareDialog title="Apps" close={close} footer={<button type="button" className="button" onClick={() => openConnectorSettings()}>Connect an app…</button>}>
    <section aria-label="Connected apps" className="flex flex-col gap-1">
      <h3>Connected</h3>
      {!connected.length && <p className="text-xs leading-5 text-muted">No apps connected yet.</p>}
      <div className="share-list">
        {connected.map((row) => {
          const users = view.roster.bots.filter((bot) => chosen(bot).includes(row.id));
          const expanded = open === row.id;
          return <div key={row.id} className="flex flex-col">
            <div className="share-row items-center">
              <ConnectorMark id={row.id} name={row.name} />
              <span className="share-row-copy"><strong>{row.name}</strong>
                <span>{row.label ? `${row.label} · ` : ""}{users.length ? `Used by ${users.map((bot) => bot.name).join(", ")}` : "No bot uses it"}</span></span>
              <button type="button" className="button" aria-expanded={expanded} aria-label={`Which bots can use ${row.name}`} onClick={() => setOpen(expanded ? null : row.id)}>{expanded ? "Done" : "Change"}</button>
            </div>
            {expanded && <div className="crew-members mb-2" role="group" aria-label={`Bots that can use ${row.name}`}>
              {view.roster.bots.map((bot) => <label key={bot.id}>
                <input type="checkbox" checked={chosen(bot).includes(row.id)} onChange={(event) => void toggle(bot, row.id, event.target.checked)} />
                <BotAvatar bot={bot} size={24} /><span className="text-[13px]">{bot.name}</span>
              </label>)}
              {!view.roster.bots.length && <p className="px-1 text-xs text-muted">Create a bot first.</p>}
            </div>}
          </div>;
        })}
      </div>
    </section>
    {others.length > 0 && <section aria-label="Available apps" className="flex flex-col gap-1">
      <h3>Available</h3>
      <div className="share-list">
        {others.slice(0, 12).map((row) => <div key={row.id} className="share-row items-center">
          <ConnectorMark id={row.id} name={row.name} />
          <span className="share-row-copy"><strong>{row.name}</strong><span>{row.problem ?? row.description}</span></span>
          <button type="button" className="button" onClick={() => openConnectorSettings()}>Connect</button>
        </div>)}
      </div>
    </section>}
    <Problem text={problem || loadProblem} />
  </ShareDialog>;
}
