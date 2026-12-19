import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { Turn } from "../../../../shared.js";
import { ROOMS_FEATURE, type RoomsApi } from "../../../../crew-rooms.js";
import { crewFeature } from "../../view.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { Gauge } from "lucide-react";
import { useComposerMenu } from "../../composer/accessory-menu.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { formatCredits } from "../shell/api.js";
import { runFacts } from "./aggregate.js";
import { formatPercent, formatTokens } from "./format.js";
import { chatModels } from "./LimitCard.js";
import { allowanceFor, useAccountUsage, usageState } from "./usage.js";

/** Credits a chat used today and in total, and the split by model, from its turns' events. */
export function chatUsage(turns: readonly Turn[], now: number): { today: number; total: number; byModel: Array<{ model: string; credits: number; tokens: number }> } {
  const midnight = new Date(new Date(now).getFullYear(), new Date(now).getMonth(), new Date(now).getDate()).getTime();
  let today = 0, total = 0;
  const models = new Map<string, { credits: number; tokens: number }>();
  for (const turn of turns) {
    const facts = runFacts(turn.events);
    const at = turn.events[0]?.ts ?? 0;
    for (const [model, share] of Object.entries(facts.byModel)) {
      total += share.credits;
      if (at >= midnight) today += share.credits;
      const entry = models.get(model) ?? { credits: 0, tokens: 0 };
      entry.credits += share.credits; entry.tokens += share.tokens; models.set(model, entry);
    }
  }
  return { today, total, byModel: [...models].map(([model, entry]) => ({ model, ...entry })).sort((a, b) => b.credits - a.credits) };
}

const rooms = crewFeature<RoomsApi>(ROOMS_FEATURE);

/**
 * A channel's turns across all its threads (every member's runs), read again when a run starts or
 * ends. The open thread's turns come live from the view. Null outside a channel.
 */
export function useChannelTurns(view: CrewView): Turn[] | null {
  const channel = view.channel;
  const [read, setRead] = useState<{ channelId: string; byConversation: Map<string, Turn[]> } | null>(null);
  const runs = view.state.active.map((run) => run.runId).join(",");
  useEffect(() => {
    if (!channel) { setRead(null); return; }
    let current = true;
    void (async () => {
      const threads = await rooms.threads(channel.id).catch(() => []);
      const ids = [...new Set([channel.conversationId, ...threads.map((thread) => thread.conversationId)])];
      const histories = await Promise.all(ids.map(async (id) => [id, await window.desktop.history(id).catch(() => [] as Turn[])] as const));
      if (current) setRead({ channelId: channel.id, byConversation: new Map(histories) });
    })();
    return () => { current = false; };
  }, [channel?.id, runs]);
  return useMemo(() => {
    if (!channel || read?.channelId !== channel.id) return channel ? view.turns : null;
    const byConversation = new Map(read.byConversation);
    if (view.conversationId) byConversation.set(view.conversationId, view.turns);
    return [...byConversation.values()].flat();
  }, [channel?.id, read, view.conversationId, view.turns]);
}

/** Header chip: the open chat's credits today and in total; the split by model on hover or focus. In a channel, all of its threads. */
export function ChatUsageChip({ view }: { view: CrewView }) {
  const t = useT();
  const modelName = useModelName();
  const id = useId();
  const [open, setOpen] = useState(false);
  const leave = useRef<number | undefined>(undefined);
  const channelTurns = useChannelTurns(view);
  const turns = channelTurns ?? view.turns;
  const usage = useMemo(() => chatUsage(turns, Date.now()), [turns]);
  if (!view.conversationId || usage.total <= 0) return null;
  const show = () => { window.clearTimeout(leave.current); setOpen(true); };
  const hide = () => { window.clearTimeout(leave.current); leave.current = window.setTimeout(() => setOpen(false), 120); };
  const label = t(channelTurns ? "insights.chip.channelLabel" : "insights.chip.label", { today: formatCredits(usage.today), total: formatCredits(usage.total) });
  return <span className="insights-chip-wrap" onMouseEnter={show} onMouseLeave={hide}>
    <button type="button" className="insights-chip" aria-label={label} aria-describedby={open ? id : undefined} aria-expanded={open}
      onFocus={show} onBlur={hide} onClick={() => setOpen((value) => !value)} onKeyDown={(event) => { if (event.key === "Escape") setOpen(false); }}>
      <span>{formatCredits(usage.today)}</span><span className="insights-chip-sep" aria-hidden>/</span><span>{formatCredits(usage.total)}</span>
    </button>
    {open && <div className="insights-popover" role="tooltip" id={id}>
      <div className="insights-popover-row"><span>{t("insights.chip.today")}</span><strong>{formatCredits(usage.today)}</strong></div>
      <div className="insights-popover-row"><span>{t("insights.chip.total")}</span><strong>{formatCredits(usage.total)}</strong></div>
      <h6>{t("insights.byModel")}</h6>
      {usage.byModel.map((row) => <div className="insights-popover-row" key={row.model}>
        <span title={row.model}>{row.model ? modelName(row.model) : t("insights.unknownModel")}</span>
        <strong>{formatCredits(row.credits)}<small>{t("insights.tokensAmount", { amount: formatTokens(row.tokens) })}</small></strong>
      </div>)}
      {channelTurns && <p className="insights-popover-unit">{t("insights.chip.channelScope")}</p>}
      <p className="insights-popover-unit">{t("insights.chip.unit")}</p>
    </div>}
  </span>;
}

/** A ring beside the model name: the share of today's plan allowance this chat's model has used. */
export function UsageRing({ view }: { view: CrewView }) {
  const t = useT();
  const usage = useAccountUsage();
  const allowance = allowanceFor(usage?.daily, chatModels(view));
  const percent = Math.max(0, allowance?.percent ?? 0);
  const state = usageState(percent);
  const label = t("insights.ring.label", { percent: formatPercent(percent) });
  const detail = allowance ? t("insights.ring.detail", { used: formatTokens(allowance.used), limit: formatTokens(allowance.limit), unit: t(allowance.unit === "credits" ? "insights.ring.credits" : "insights.ring.tokens") }) : "";
  // A calm day's usage is a "+" menu line; near or at the limit, the ring shows in the box.
  const inMenu = useComposerMenu("insights-ring", allowance ? [{ id: "insights-ring", label, hint: detail, icon: <Gauge size={15} /> }] : null, 190);
  if (!allowance || (inMenu && state === "ok")) return null;
  const radius = 6, circumference = 2 * Math.PI * radius;
  return <span className="insights-ring" data-state={state} role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(Math.min(100, percent))}
    aria-valuetext={`${formatPercent(percent)}. ${detail}`} title={`${label}. ${detail}`} tabIndex={0}>
    <svg width={16} height={16} viewBox="0 0 16 16" aria-hidden>
      <circle cx={8} cy={8} r={radius} className="insights-ring-track" />
      <circle cx={8} cy={8} r={radius} className="insights-ring-value" strokeDasharray={`${(Math.min(100, percent) / 100) * circumference} ${circumference}`} transform="rotate(-90 8 8)" />
    </svg>
  </span>;
}
