/**
 * The swarm card: a bot's `swarm` call (or the person's `/swarm`) in the chat as one card, "Swarm:
 * <task>", how many parts at once on which model, then "done of total" with a row per part that opens
 * its thread. Progress comes from the threads feature's "swarm" event while the parts run.
 */
import { useState } from "react";
import { Check, Circle, LoaderCircle, X } from "lucide-react";
import type { SwarmPart, SwarmProgress } from "../../../../main/crew-features/threads.js";
import { Card, ModelName } from "../../../ui/index.js";
import type { ToolView } from "../../../events.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewShell } from "../../shell.js";
import { useCrewFeatureEvent } from "../../view.js";
import { t, useT } from "../../locales/use-locale.js";
import "./swarm.css";

/** The latest progress of each swarm, by conversation and task, kept while the window is open. */
const seen = new Map<string, SwarmProgress>();
const keyOf = (conversationId: string, task: string) => `${conversationId}\n${task}`;

const MARKS: Record<SwarmPart["status"], typeof Check> = { starting: Circle, working: LoaderCircle, done: Check, failed: X };

function SwarmCard({ tool, running, view }: { tool: ToolView; running: boolean; view: CrewView }) {
  useT();
  const shell = useCrewShell();
  const task = typeof tool.args.task === "string" ? tool.args.task : "";
  const items = Array.isArray(tool.args.items) ? tool.args.items.filter((item): item is string => typeof item === "string") : [];
  const key = keyOf(view.conversationId ?? "", task);
  const [progress, setProgress] = useState(() => seen.get(key));
  useCrewFeatureEvent("threads", "swarm", (payload) => {
    const next = payload as SwarmProgress;
    if (next?.conversationId !== view.conversationId || next.task !== task) return;
    seen.set(key, next);
    setProgress(next);
  });
  const bot = view.roster.bots.find((entry) => entry.id === (progress?.botId ?? view.bot?.id));
  const parts: SwarmPart[] = progress?.parts ?? items.map((item) => ({ item, status: tool.done ? (tool.error ? "failed" : "done") : "starting" }));
  const done = parts.filter((part) => part.status === "done").length;
  const limit = bot?.settings.threadLimit ?? shell.crewSettings?.defaultThreadLimit ?? parts.length;
  const atOnce = Math.min(parts.length, limit);
  return <Card className="crew-swarm" aria-label={t("chatActions.swarmTitle", { task })}>
    <p className="crew-swarm-title">{t("chatActions.swarmTitle", { task })}</p>
    <p className="crew-card-meta">{t("chatActions.swarmMeta", { count: parts.length, atOnce })}{bot ? <> · <ModelName id={bot.model} /></> : null}</p>
    <p className="crew-card-meta" role="status">{t("chatActions.swarmProgress", { done, total: parts.length })}</p>
    <ol className="crew-swarm-parts">
      {parts.map((part, index) => {
        const Mark = MARKS[part.status];
        const label = part.item.replace(/\s+/g, " ");
        return <li key={index} data-status={part.status}>
          <Mark size={13} aria-hidden="true" className={part.status === "working" && running ? "animate-spin" : undefined} />
          {part.conversationId && bot ? <button type="button" className="crew-card-link truncate" title={label}
            onClick={() => view.select({ kind: "bot", id: bot.id, thread: part.conversationId! })}>{label}</button>
            : <span className="truncate" title={label}>{label}</span>}
          <span className="crew-card-meta">{t(`chatActions.swarmPart.${part.status}`)}</span>
        </li>;
      })}
    </ol>
  </Card>;
}

messageRenderers.register(toolRenderer({ id: "swarm-card", tool: "swarm", render: ({ tool, running, view }) => <SwarmCard tool={tool} running={running} view={view} /> }));
