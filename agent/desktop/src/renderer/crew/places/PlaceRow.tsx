import { FolderOpen } from "lucide-react";
import type { MenuEntry } from "../../ui/index.js";
import type { CrewChat, CrewPlace } from "../../../shared.js";
import { useComposerMenu } from "../composer/accessory-menu.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { useCrewPlace } from "./context.js";
import { folderOf, isMissing, placeIdOf, placeOfWorkspace, problemText } from "./model.js";
import { useT } from "../locales/use-locale.js";

/**
 * The message box's "+" row for places, once there are two: the places this bot can work in, the
 * current one checked. A conversation keeps its folder, so choosing another place starts a new thread
 * with the bot there. Channels keep the folder they were created with, so they get no row.
 */
export function PlaceRow({ chat }: { chat: CrewChat }) {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const { places, refresh } = useCrewPlace();
  const bot = chat.kind === "bot" ? view.roster.bots.find((entry) => entry.id === chat.id) : undefined;
  const conversationId = shell.conversationOf(chat);
  const workspace = view.state.conversations.find((conversation) => conversation.id === conversationId)?.workspace;
  const current = placeOfWorkspace(workspace, places);
  const working = shell.status(chat).working;
  const newThreads = bot ? places.places.find((place) => place.id === placeIdOf(bot.settings.folder, places)) : undefined;

  async function choose(place: CrewPlace) {
    if (!bot || place.id === current.id) return;
    try { view.select(await window.desktop.crew.newThread(bot.id, folderOf(place))); refresh(); await view.refresh(); }
    catch (error) { view.report(problemText(error)); }
  }
  const entries: MenuEntry[] | null = bot && places.places.length >= 2 ? [{
    id: "places-work-in", label: t("shellui.places.workIn"), icon: <FolderOpen size={15} />, disabled: working,
    ...(working ? { hint: t("shellui.places.waitTurn") } : {}),
    submenu: [
      ...places.places.map((place): MenuEntry => ({ id: `places-work-in-${place.id}`, label: place.name, checked: place.id === current.id, disabled: isMissing(place),
        ...(isMissing(place) ? { hint: t("shellui.places.missing") } : {}), run: () => void choose(place) })),
      { kind: "separator", id: "places-work-in-rule" },
      { id: "places-work-in-change", label: t("shellui.places.change"), hint: t("shellui.places.newThreads", { name: newThreads?.name ?? t("shellui.places.private") }),
        run: () => shell.openSettings(bot.id, "folder") },
    ],
  }] : null;
  useComposerMenu("places-work-in", entries, 115);
  return null;
}
