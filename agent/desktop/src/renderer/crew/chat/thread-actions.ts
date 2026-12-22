import type { CrewBot, CrewChat } from "../../../shared.js";
import type { CrewShell } from "../shell.js";
import type { CrewView } from "../slots/types.js";
import { metaOf } from "../sidebar/folders.js";
import { threadChat } from "../bot-panel/model.js";
import { t } from "../locales/use-locale.js";

const crew = () => window.desktop.crew;

/** The open thread of a bot chat that is not its main conversation, or null. */
export function openThread(view: Pick<CrewView, "selected" | "bot">): { bot: CrewBot; chat: CrewChat; conversationId: string } | null {
  const { selected, bot } = view;
  if (!bot || selected?.kind !== "bot" || !selected.thread || selected.thread === bot.conversationId) return null;
  return { bot, chat: selected, conversationId: selected.thread };
}

/**
 * What the chat header and the message box's commands do to the open thread. Each leaves for the bot's
 * main conversation when the thread leaves the open list, and says what happened in a toast.
 */
export function threadActions(bot: CrewBot, conversationId: string, view: CrewView, shell: CrewShell) {
  const chat = threadChat(bot, conversationId);
  const meta = metaOf(bot, conversationId);
  const toMain = () => { if (view.selected?.kind === "bot" && view.selected.thread === conversationId) view.select({ kind: "bot", id: bot.id }); };
  return {
    pinned: meta.pinned === true,
    done: meta.done === true,
    pin: (pinned: boolean) => shell.run(() => crew().setThreadMeta(chat, { pinned })),
    markDone: (done: boolean) => shell.run(async () => {
      await crew().setThreadMeta(chat, { done });
      if (!done) return;
      toMain();
      shell.toast(t("chatActions.doneToast"), () => crew().setThreadMeta(chat, { done: false }));
    }),
    archive: () => shell.run(async () => {
      await crew().archiveThread(chat, true);
      toMain();
      shell.toast(t("chatActions.archivedToast"), () => crew().archiveThread(chat, false));
    }),
    /** Deletes after the app's confirm, which names the thread; false when the person kept it. */
    remove: async (): Promise<boolean> => {
      let removed = false;
      await shell.run(async () => {
        removed = await crew().deleteThread(chat);
        if (!removed) return;
        toMain();
        shell.toast(t("chatActions.deletedToast"));
      });
      return removed;
    },
  };
}
