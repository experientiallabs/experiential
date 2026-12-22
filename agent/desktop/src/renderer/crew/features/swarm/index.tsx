/**
 * The swarm card: a bot's `swarm` call (or the person's `/swarm`) in the chat as one card. First the
 * plan, "Swarm: <task>", how many parts run at once on which model, with Run, Edit (the instructions
 * every part gets, one part per line) and Cancel; nothing starts until Run. Then "done of total" with a
 * row per part that opens its thread. Plans and progress come from the threads feature's events.
 */
import { useEffect, useState } from "react";
import { Check, Circle, LoaderCircle, X } from "lucide-react";
import type { SwarmPart, SwarmProgress, ThreadsApi } from "../../../../main/crew-features/threads.js";
import type { SwarmPlan } from "../../../../main/crew-features/swarm-plans.js";
import { Button, Card, CardActions, ModelName, Select } from "../../../ui/index.js";
import type { ToolView } from "../../../events.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { t, useT } from "../../locales/use-locale.js";

const api = crewFeature<ThreadsApi>("threads");
/** The latest progress of each swarm, by conversation and task, kept while the window is open. */
const seen = new Map<string, SwarmProgress>();
const keyOf = (conversationId: string, task: string) => `${conversationId}\n${task}`;
const MARKS: Record<SwarmPart["status"], typeof Check> = { starting: Circle, working: LoaderCircle, done: Check, failed: X };
const AT_ONCE = Array.from({ length: 8 }, (_, index) => String(index + 1));

/** The plan waiting for this call's Run or Cancel, from the plan event or (after a reload) the feature. */
function usePlan(conversationId: string | null, task: string, done: boolean): [SwarmPlan | null, () => void] {
  const [plan, setPlan] = useState<SwarmPlan | null>(null);
  useEffect(() => {
    if (!conversationId || done) { setPlan(null); return; }
    let current = true;
    void api.plans(conversationId).then((plans) => { if (current) setPlan(plans.find((entry) => entry.task === task) ?? null); }, () => {});
    return () => { current = false; };
  }, [conversationId, task, done]);
  useCrewFeatureEvent("threads", "swarm-plan", (payload) => {
    const event = payload as { conversationId: string; id: string; open: boolean; plan?: SwarmPlan };
    if (event.conversationId !== conversationId) return;
    if (event.open && event.plan?.task === task) setPlan(event.plan);
    else if (!event.open) setPlan((current) => current?.id === event.id ? null : current);
  });
  return [plan, () => setPlan(null)];
}

function PlanView({ plan, view, close }: { plan: SwarmPlan; view: CrewView; close(): void }) {
  const t = useT();
  const [editing, setEditing] = useState(false);
  const [instructions, setInstructions] = useState(plan.instructions);
  const [lines, setLines] = useState(plan.items.join("\n"));
  const [parallel, setParallel] = useState(String(plan.parallel));
  const [problem, setProblem] = useState("");
  const items = lines.split("\n").map((line) => line.trim()).filter(Boolean);
  const bot = view.roster.bots.find((entry) => entry.id === plan.botId);
  const decide = (run: boolean) => void api.decide(plan.id, run ? { run, items, instructions, parallel: Number(parallel) } : { run }).then(close, (error: Error) =>
    setProblem(error.message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "")));
  return <>
    <p className="crew-card-meta">{t("chatActions.swarmMeta", { count: items.length, atOnce: Math.min(items.length, Number(parallel)) })}{bot ? <> · <ModelName id={bot.model} /></> : null}</p>
    {editing ? <div className="crew-swarm-edit">
      <label className="crew-field">{t("chatActions.swarmInstructions")}
        <textarea rows={3} maxLength={8000} value={instructions} onChange={(event) => setInstructions(event.target.value)} />
      </label>
      <label className="crew-field">{t("chatActions.swarmLines")}
        <textarea rows={Math.min(8, Math.max(3, items.length + 1))} value={lines} onChange={(event) => setLines(event.target.value)} />
      </label>
    </div> : <ol className="crew-swarm-parts">{plan.items.map((item, index) => <li key={index} data-status="starting">
      <Circle size={13} aria-hidden="true" /><span className="truncate" title={item}>{item.replace(/\s+/g, " ")}</span>
    </li>)}</ol>}
    <div className="crew-swarm-controls">
      <Select label={t("chatActions.swarmAtOnce")} variant="chip" value={parallel} onChange={setParallel}
        options={AT_ONCE.map((value) => ({ value, label: t("chatActions.swarmAtOnceValue", { count: Number(value) }) }))} />
      <span className="flex-1" />
      <CardActions>
        <Button size="sm" variant="ghost" onClick={() => decide(false)}>{t("chatActions.swarmCancel")}</Button>
        <Button size="sm" variant="ghost" aria-expanded={editing} onClick={() => setEditing(!editing)}>{t("chatActions.swarmEdit")}</Button>
      </CardActions>
      <Button size="sm" variant="primary" disabled={items.length < 2 || items.length > 8} onClick={() => decide(true)}>{t("chatActions.swarmRun")}</Button>
    </div>
    {(items.length < 2 || items.length > 8) && <p className="crew-card-meta" role="status">{t("chatActions.swarmSize")}</p>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </>;
}

function SwarmCard({ tool, running, view }: { tool: ToolView; running: boolean; view: CrewView }) {
  useT();
  const task = typeof tool.args.task === "string" ? tool.args.task : "";
  const items = Array.isArray(tool.args.items) ? tool.args.items.filter((item): item is string => typeof item === "string") : [];
  const key = keyOf(view.conversationId ?? "", task);
  const [progress, setProgress] = useState(() => seen.get(key));
  const [plan, closePlan] = usePlan(view.conversationId, task, tool.done);
  useCrewFeatureEvent("threads", "swarm", (payload) => {
    const next = payload as SwarmProgress;
    if (next?.conversationId !== view.conversationId || next.task !== task) return;
    seen.set(key, next);
    setProgress(next);
  });
  const title = <p className="crew-swarm-title">{t("chatActions.swarmTitle", { task })}</p>;
  if (plan && !progress) return <Card className="crew-swarm" aria-label={t("chatActions.swarmTitle", { task })}>{title}<PlanView plan={plan} view={view} close={closePlan} /></Card>;
  // Cancelled before it ran: the card says so, with nothing below.
  if (tool.done && tool.error && !progress) return <Card className="crew-swarm" aria-label={t("chatActions.swarmTitle", { task })}>{title}
    <p className="crew-card-meta" role="status">{t("chatActions.swarmCancelled")}</p></Card>;
  const bot = view.roster.bots.find((entry) => entry.id === (progress?.botId ?? view.bot?.id));
  const parts: SwarmPart[] = progress?.parts ?? items.map((item) => ({ item, status: tool.done ? "done" : "starting" }));
  const done = parts.filter((part) => part.status === "done").length;
  return <Card className="crew-swarm" aria-label={t("chatActions.swarmTitle", { task })}>
    {title}
    <p className="crew-card-meta">{t("chatActions.swarmMeta", { count: parts.length, atOnce: Math.min(parts.length, progress?.parallel ?? parts.length) })}{bot ? <> · <ModelName id={bot.model} /></> : null}</p>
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
