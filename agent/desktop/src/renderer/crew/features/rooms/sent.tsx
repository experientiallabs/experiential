import { ArrowUpRight, ChevronRight } from "lucide-react";
import type { ToolView } from "../../../events.js";
import { StatusDot } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { botNamed, sentTo } from "./live-model.js";

/**
 * A talk_to_bot or post_to_room call: one row saying where the words went ("Sent to Orin in Nova,
 * Orin"), with the target's name as a chip that opens it. A refusal says so, its reason behind Details.
 */
export function SentRow({ tool, view }: { tool: ToolView; view: CrewView }) {
  const t = useT();
  const channel = sentTo(view.roster, view.bot?.id, tool);
  const bot = tool.name === "talk_to_bot" ? botNamed(view.roster.bots, tool.args.bot, view.bot?.id) : undefined;
  const target = bot?.name ?? channel?.name ?? (typeof tool.args.bot === "string" ? tool.args.bot : t("teams.problems.aBot"));
  const failed = tool.error;
  const label = failed ? t("teams.live.notSent", { name: target })
    : bot ? t("teams.live.sentToBot", { name: bot.name }) : t("teams.live.postedIn", { name: target });
  return <div className="crew-sent-row" role="group" aria-label={label} data-state={failed ? "failed" : tool.done ? "done" : "sending"}>
    <StatusDot status={failed ? "error" : tool.done ? "on" : "working"} />
    <span className="min-w-0 truncate">{label}</span>
    {!failed && channel && <button type="button" className="crew-sent-chip" aria-label={t("teams.live.openChannel", { name: channel.name })}
      onClick={() => view.select({ kind: "channel", id: channel.id })}>
      <span className="truncate">{channel.name}</span><ArrowUpRight size={12} aria-hidden="true" />
    </button>}
    {failed && tool.output && <details className="crew-handoff-details"><summary><ChevronRight size={12} aria-hidden="true" />{t("ui.details")}</summary><p>{tool.output.replace(/^Error:\s*/, "")}</p></details>}
  </div>;
}
