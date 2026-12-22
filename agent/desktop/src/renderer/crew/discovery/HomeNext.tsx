import { X } from "lucide-react";
import { openSettings } from "../../components/SettingsDialog.js";
import { Button, IconButton } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { useCrewShell } from "../shell.js";
import type { CrewView } from "../slots/types.js";
import { newItems } from "../slots/workspace.js";
import { dismissNext, exposed, useDiscovery, type DiscoveryView, type NextId } from "./store.js";

export interface NextStep { id: NextId; title: string; action: string; run(): void }

/**
 * The one next step Home suggests: the first one, in order, that the person has not reached or put
 * away (a second bot, a channel, an automation, a connector). Null once there is nothing left, under
 * Show all features, and on installs that turn hints off.
 */
export function nextStep(discovery: DiscoveryView | null, view: Pick<CrewView, "roster">, words: {
  secondBot(): Omit<NextStep, "id">; channel(a: string, b: string): Omit<NextStep, "id">; automation(name: string): Omit<NextStep, "id">; connector(name: string): Omit<NextStep, "id">;
}): NextStep | null {
  if (!discovery || discovery.showAll || discovery.hintsOff) return null;
  const bots = view.roster.bots.filter((bot) => !bot.archivedAt);
  const open = (id: NextId) => !discovery.dismissedNext.includes(id);
  if (!bots.length) return null;
  if (bots.length === 1 && open("second-bot")) return { id: "second-bot", ...words.secondBot() };
  if (bots.length >= 2 && view.roster.channels.length === 0 && open("channel")) return { id: "channel", ...words.channel(bots[0]!.name, bots[1]!.name) };
  if (!exposed(discovery, "automations") && exposed(discovery, "first-reply") && open("automation")) return { id: "automation", ...words.automation(bots[0]!.name) };
  if (!exposed(discovery, "connectors") && exposed(discovery, "automations") && open("connector")) return { id: "connector", ...words.connector(bots[0]!.name) };
  return null;
}

/** Home's Next block: one suggestion, one action, a way to put it away. No paragraph. */
export function HomeNext({ view }: { view: CrewView }) {
  const t = useT();
  const shell = useCrewShell();
  const step = nextStep(useDiscovery(), view, {
    secondBot: () => ({ title: t("discovery.nextSecondBot"), action: t("discovery.nextBrowseBots"), run: shell.openGallery }),
    channel: (a, b) => ({ title: t("discovery.nextChannel", { a, b }), action: t("crew.sidebar.newChannel"), run: shell.newChannel }),
    automation: (name) => ({ title: t("discovery.nextAutomation", { name }), action: t("automations.newAutomation"), run: () => newItems.entries().find((item) => item.id === "automation")?.run(view) }),
    connector: (name) => ({ title: t("discovery.nextConnector", { name }), action: t("settings.connectors"), run: () => openSettings("connectors") }),
  });
  if (!step) return null;
  return <div className="crew-home-block" data-next={step.id}>
    <div className="crew-home-blockhead"><h2>{t("discovery.next")}</h2></div>
    <div className="crew-home-next">
      <span className="crew-home-row-title">{step.title}</span>
      <Button size="sm" onClick={step.run}>{step.action}</Button>
      <IconButton size={24} label={t("discovery.nextDismiss")} icon={<X size={14} />} onClick={() => dismissNext(step.id)} />
    </div>
  </div>;
}
