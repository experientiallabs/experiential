/**
 * A cloud bot's window header and right-hand panel. Both replace the local ones while its cloud
 * chat is open: nothing local applies to it (its folder, a call, the computer, its local files and
 * threads). The header names the bot with its machine's state; the panel holds the state, Keep on,
 * the schedule with its next and last run, usage in credits, and the session's actions.
 */
import { useEffect, useState } from "react";
import { MoreHorizontal } from "lucide-react";
import type { CloudAgent } from "../../../../cloud-types.js";
import type { CrewBot } from "../../../../shared.js";
import { BotAvatar } from "../../Avatar.js";
import { Button, Credits, IconButton, Menu, Switch, useMenu } from "../../../ui/index.js";
import { useCloudMenu, type CloudMenuOptions } from "../../cloud/menu.js";
import { cloudProblem, lastRunLine, scheduleSummary } from "../../cloud/model.js";
import { CloudMark, idleLine, priceLine, ProblemLine, whenText } from "../../cloud/parts.js";
import { cloudCall, CloudError, rememberAgent, useCloudStore } from "../../cloud/store.js";
import { useT } from "../../locales/use-locale.js";

export function CloudHeader({ bot, agent }: { bot: CrewBot; agent: CloudAgent | undefined }) {
  return <span className="flex min-w-0 flex-1 items-center gap-2" data-testid="cloud-header">
    <BotAvatar bot={bot} size={24} />
    <strong className="truncate text-[13px] font-semibold" title={bot.name}>{bot.name}</strong>
    {agent && <CloudMark agent={agent} word />}
  </span>;
}

/** The last 30 days in credits (cloud machine and model together), read when the panel opens. */
function useUsageTotal(agentId: string): number | null {
  const [total, setTotal] = useState<number | null>(null);
  useEffect(() => {
    let current = true;
    cloudCall(window.desktop.cloud.usage(agentId, "30d")).then((usage) => { if (current) setTotal(usage.container.credits + (usage.tokens?.credits ?? 0)); }, () => {});
    return () => { current = false; };
  }, [agentId]);
  return total;
}

function Row({ title, children, action }: { title: string; children?: React.ReactNode; action?: React.ReactNode }) {
  return <section className="cloud-panel-row">
    <div className="flex items-center gap-3"><h3 className="min-w-0 flex-1 text-[13px] font-medium">{title}</h3>{action}</div>
    {children && <div className="mt-1 flex flex-col gap-0.5 text-xs text-muted">{children}</div>}
  </section>;
}

export function CloudPanel({ bot, agent, menuOptions }: { bot: CrewBot; agent: CloudAgent; menuOptions: Omit<CloudMenuOptions, "failed"> }) {
  const t = useT();
  const store = useCloudStore();
  const [problem, setProblem] = useState<CloudError | null>(null);
  const menu = useCloudMenu(agent, { ...menuOptions, failed: setProblem });
  const anchor = useMenu();
  const usage = useUsageTotal(agent.agentId);
  const model = store.models?.find((entry) => entry.slug === agent.model)?.name ?? agent.model;
  const schedule = agent.schedule;
  const keepOn = (on: boolean) => void cloudCall(window.desktop.cloud.update(agent.agentId, { keepOn: on })).then(rememberAgent, setProblem);
  const capabilities = store.capabilities;
  return <aside className="cloud-panel" aria-label={t("cloud.panel.label", { name: bot.name })} data-testid="cloud-panel">
    <header className="flex items-center gap-3">
      <BotAvatar bot={bot} size={36} />
      <div className="min-w-0 flex-1">
        <h2 className="truncate text-heading font-semibold">{bot.name}</h2>
        <p className="truncate text-xs text-muted" title={agent.model}>{model}</p>
      </div>
      <IconButton size={28} label={t("cloud.menu.label", { name: bot.name })} aria-haspopup="menu" aria-expanded={anchor.anchor !== null}
        onClick={(event) => anchor.toggle(event.currentTarget)} icon={<MoreHorizontal size={16} aria-hidden="true" />} />
      {anchor.anchor && <Menu entries={menu.entries} anchor={anchor.anchor} label={t("cloud.menu.label", { name: bot.name })} close={anchor.close} align="end" />}
    </header>
    {problem && <ProblemLine error={problem} dismiss={() => setProblem(null)} />}
    <Row title={t("cloud.panel.state")}><CloudMark agent={agent} word /></Row>
    <Row title={t("cloud.menu.keepOn")} action={<Switch checked={agent.keepOn} label={t("cloud.menu.keepOn")} onChange={(event) => keepOn(event.target.checked)} />}>
      <span>{agent.keepOn ? t("cloud.idle.never") : idleLine(capabilities?.idleStopSeconds) ?? t("cloud.panel.sleepsWhenIdle")}</span>
      {priceLine(capabilities?.pricePerMinuteCredits) && <span>{priceLine(capabilities?.pricePerMinuteCredits)}</span>}
    </Row>
    <Row title={t("cloud.panel.schedule")} action={<Button size="sm" variant="ghost" onClick={() => menu.open("schedule")}>{t(schedule ? "cloud.panel.edit" : "cloud.panel.add")}</Button>}>
      {schedule ? <>
        <span className="text-ink-soft">{scheduleSummary(schedule)}</span>
        <span data-testid="cloud-panel-next">{schedule.enabled && schedule.nextAt ? t("cloud.schedule.next", { when: whenText(schedule.nextAt) }) : t("cloud.schedule.paused")}</span>
        {schedule.lastRun && <span data-cloud-outcome={schedule.lastRun.outcome}>{lastRunLine(schedule.lastRun, whenText(schedule.lastRun.at))}</span>}
      </> : <span>{t("cloud.panel.noSchedule")}</span>}
    </Row>
    <Row title={t("cloud.panel.usage")} action={<Button size="sm" variant="ghost" onClick={() => menu.open("usage")}>{t("cloud.panel.details")}</Button>}>
      <span data-testid="cloud-panel-usage">{usage === null ? t("cloud.usage.loading") : <Credits credits={usage} />}</span>
    </Row>
    {agent.lastError && <p className="text-xs text-muted" title={agent.lastError}>{cloudProblem({ code: "failed", status: 0, message: agent.lastError }).text}</p>}
    {menu.dialogs}
  </aside>;
}
