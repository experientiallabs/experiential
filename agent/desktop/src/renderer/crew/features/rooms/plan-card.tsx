import { Card } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import type { CrewView } from "../../slots/types.js";

interface PlanOperation { op?: unknown; bot?: unknown; name?: unknown; role?: unknown; personality?: unknown; model?: unknown }
const text = (value: unknown) => typeof value === "string" ? value.trim() : "";

/** One line of a lead's team plan, in plain words: who is made or changed, and what changes. */
export function planLine(t: ReturnType<typeof useT>, operation: PlanOperation, botName: (value: string) => string): string {
  const changes = [text(operation.role) && t("roster.plan.role", { role: text(operation.role) }), text(operation.model) && t("roster.plan.model", { model: text(operation.model) }),
    text(operation.personality) && t("roster.plan.instructions")].filter(Boolean).join(", ");
  if (operation.op === "create") return t(changes ? "roster.plan.create" : "roster.plan.createBare", { name: text(operation.name) || "?", changes });
  const who = botName(text(operation.bot));
  const renamed = text(operation.name) && text(operation.name) !== who ? text(operation.name) : "";
  return t("roster.plan.update", { name: who, changes: [renamed && t("roster.plan.rename", { name: renamed }), changes].filter(Boolean).join(", ") || t("roster.plan.nothing") });
}

/** A lead's propose_team_setup as one plan the person reads before allowing it: the reason and every operation. */
function PlanCard({ args, done, failed, output, view }: { args: Record<string, unknown>; done: boolean; failed: boolean; output: string; view: CrewView }) {
  const t = useT();
  const operations = Array.isArray(args.operations) ? args.operations as PlanOperation[] : [];
  const botName = (value: string) => view.roster.bots.find((bot) => bot.id === value || bot.name.toLowerCase() === value.replace(/^@/, "").toLowerCase())?.name ?? value;
  return <Card className="crew-handoff" aria-label={t("roster.plan.title")}>
    <div className="crew-handoff-head"><strong>{t("roster.plan.title")}</strong>
      <span className="text-xs text-muted">{done ? failed ? t("roster.plan.notApplied") : t("roster.plan.applied") : t("roster.plan.waiting")}</span></div>
    {text(args.reason) && <p className="text-[13px] leading-6 text-ink-soft">{text(args.reason)}</p>}
    <ol className="crew-plan-list">{operations.map((operation, index) => <li key={index}>{planLine(t, operation, botName)}</li>)}</ol>
    {done && failed && output && <p role="alert" className="text-xs text-danger">{output.split("\n")[0]}</p>}
  </Card>;
}

messageRenderers.register(toolRenderer({ id: "team-plan", tool: "propose_team_setup",
  render: ({ tool, view }) => <PlanCard args={tool.args} done={tool.done} failed={tool.error} output={tool.output} view={view} /> }));
