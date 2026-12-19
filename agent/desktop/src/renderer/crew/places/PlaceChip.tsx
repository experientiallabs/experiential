import { useEffect } from "react";
import { Menu, useMenu, type MenuEntry } from "../../ui/index.js";
import type { CrewChat, CrewPlace } from "../../../shared.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { useCrewPlace } from "./context.js";
import { folderOf, isMissing, placeIdOf, placeOfWorkspace, problemText } from "./model.js";
import { PlaceMark } from "./PlaceMark.js";
import { useT } from "../locales/use-locale.js";

/**
 * The composer's place chip: where this conversation works. A conversation keeps its folder, so
 * choosing another place starts a new thread with the bot there. A channel's chip only tells.
 */
export function PlaceChip({ chat }: { chat: CrewChat }) {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const { places, refresh } = useCrewPlace();
  const menu = useMenu();
  const conversationId = shell.conversationOf(chat);
  const workspace = view.state.conversations.find((conversation) => conversation.id === conversationId)?.workspace;
  const channel = chat.kind === "channel" ? view.roster.channels.find((entry) => entry.id === chat.id) : undefined;
  const bot = chat.kind === "bot" ? view.roster.bots.find((entry) => entry.id === chat.id) : undefined;
  const current = channel ? places.places.find((place) => place.id === placeIdOf(channel.folder, places)) ?? placeOfWorkspace(workspace, places) : placeOfWorkspace(workspace, places);
  const working = shell.status(chat).working;
  const newThreads = bot ? places.places.find((place) => place.id === placeIdOf(bot.settings.folder, places)) : undefined;
  useEffect(() => { if (working) menu.close(); }, [working]);

  async function choose(place: CrewPlace) {
    if (!bot || place.id === current.id) return;
    try { view.select(await window.desktop.crew.newThread(bot.id, folderOf(place))); refresh(); await view.refresh(); }
    catch (error) { view.report(problemText(error)); }
  }
  const entries: MenuEntry[] = bot ? [
    { kind: "heading", id: "where", label: t("shellui.places.where") },
    ...places.places.map((place): MenuEntry => ({ id: place.id, label: place.name, checked: place.id === current.id, disabled: isMissing(place),
      ...(isMissing(place) ? { hint: t("shellui.places.missing") } : {}), run: () => void choose(place) })),
    { kind: "separator", id: "s" },
    { id: "change", label: t("shellui.places.change"), checked: false, hint: t("shellui.places.newThreads", { name: newThreads?.name ?? t("shellui.places.private") }),
      run: () => shell.openSettings(bot.id, "folder") },
  ] : [];

  const title = channel ? t("shellui.places.channelWorksIn", { name: current.name }) : working ? t("shellui.places.waitTurn") : t("shellui.overview.worksIn", { path: current.name });
  return <div className="crew-place-chip-wrap">
    <button type="button" className="crew-place-chip" aria-label={t("shellui.places.where")} title={title}
      aria-haspopup={channel ? undefined : "menu"} aria-expanded={channel ? undefined : !!menu.anchor} aria-disabled={!!channel || working || undefined}
      onClick={(event) => { if (!channel && !working && bot) menu.toggle(event.currentTarget); }}>
      <PlaceMark place={{ ...current, missing: isMissing(current) }} size={20} />
    </button>
    {menu.anchor && bot && <Menu label={t("shellui.places.where")} anchor={menu.anchor} close={menu.close} side="above" entries={entries} />}
  </div>;
}
