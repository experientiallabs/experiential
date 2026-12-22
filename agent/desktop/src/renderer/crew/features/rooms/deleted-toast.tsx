import { useToast } from "../../../ui/index.js";
import { useCrewFeatureEvent } from "../../view.js";
import { t } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";

/**
 * A bot deleted on a lead's request (propose_bot_deletion, after the user chose Delete on its card)
 * gets the same "Deleted Orin" toast with Undo as a deletion from the menu, for the seconds before
 * its chats are gone.
 */
export function BotDeletedToast({ view }: { view: CrewView }) {
  const toasts = useToast();
  // A bot a lead made (create_bot): the toast's Undo removes it again.
  useCrewFeatureEvent("rooms", "bot-created", (payload) => {
    const { id, name } = (payload ?? {}) as { id?: unknown; name?: unknown };
    if (typeof id !== "string" || typeof name !== "string") return;
    void view.refresh();
    toasts.push(t("roster.created", { name }), { undo: async () => {
      if (await window.desktop.crew.removeBot(id)) await view.refresh();
    } });
  });
  useCrewFeatureEvent("rooms", "bot-deleted", (payload) => {
    const { id, name } = (payload ?? {}) as { id?: unknown; name?: unknown };
    if (typeof id !== "string" || typeof name !== "string") return;
    void view.refresh();
    toasts.push(t("ui.deleted", { name }), { undo: async () => {
      if (await window.desktop.crew.restoreBot(id)) await view.refresh();
    } });
  });
  return null;
}
