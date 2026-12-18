import type { CrewChannel } from "../../../../shared.js";
import type { RoomThread } from "../../../../crew-rooms.js";
import type { MenuEntry } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { threadName } from "./model.js";
import { reloadChannel, roomsApi } from "./store.js";
import { t } from "../../locales/use-locale.js";
import { useCrewShell } from "../../shell.js";

/** A conversation's own turn limit: the roster's one per-conversation setting (`setTurnLimit`), read and saved. */
export interface TurnLimitControl { current(conversationId: string): number | null; save(conversationId: string, minutes: number | null): Promise<void> }

/** The turn-limit control over the shell's crew settings; call it at a component's top level. */
export function useTurnLimit(): TurnLimitControl {
  const shell = useCrewShell();
  return {
    current: (conversationId) => shell.crewSettings?.turnLimits[conversationId] ?? null,
    save: async (conversationId, minutes) => {
      await window.desktop.crew.setTurnLimit(conversationId, minutes);
      await shell.refreshSettings();
    },
  };
}

const problem = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** Opens one of a channel's threads in the window. */
export function openThreadOf(view: CrewView, channel: CrewChannel, conversationId: string): void {
  view.select({ kind: "channel", id: channel.id, ...(conversationId === channel.conversationId ? {} : { thread: conversationId }) });
}

/** Runs a thread change, then reads the channel again; a failure shows in the error strip. */
export function change(view: CrewView, channel: CrewChannel, action: () => Promise<unknown>): Promise<void> {
  return action().then(() => reloadChannel(channel.id), (error) => view.report(problem(error)));
}

const LIMITS: { label: string; minutes: number | null }[] = [
  { label: "teams.thread.limitDefault", minutes: null }, { label: "teams.thread.limit30", minutes: 30 }, { label: "teams.thread.limit60", minutes: 60 }, { label: "teams.thread.limit120", minutes: 120 },
];

/**
 * A thread's menu: pin, rename, close or reopen, time per turn (a submenu with the current one checked),
 * fork, archive and delete. `rename` starts the inline rename of whoever shows the menu; `opened` gets a forked copy's id.
 */
export function threadActions(view: CrewView, channel: CrewChannel, thread: RoomThread & { main?: boolean; firstLine?: string }, options: {
  rename?: () => void; opened?: (conversationId: string) => void; defaultMinutes: number; turnLimit: TurnLimitControl;
}): MenuEntry[] {
  const id = thread.conversationId;
  const update = (next: Parameters<typeof roomsApi.updateThread>[2]) => void change(view, channel, () => roomsApi.updateThread(channel.id, id, next));
  const main = thread.main ?? id === channel.conversationId;
  const limit = options.turnLimit.current(id);
  return [
    { id: "pin", label: thread.pinned ? t("crew.sidebar.unpin") : t("crew.sidebar.pin"), run: () => update({ pinned: !thread.pinned }) },
    // After the menu has closed and given focus back, so the inline field keeps it.
    ...(options.rename ? [{ id: "rename", label: t("teams.dept.menu.rename"), run: () => { setTimeout(options.rename!, 0); } }] : []),
    { id: "close", label: thread.closedAt ? t("teams.thread.reopen") : t("teams.thread.close"), run: () => update({ closed: !thread.closedAt }) },
    { id: "limit", label: t("teams.thread.timePerTurn"), submenu: LIMITS.map((entry): MenuEntry => ({
      id: `limit-${entry.minutes ?? "default"}`, label: t(entry.label, { count: options.defaultMinutes }), checked: limit === entry.minutes,
      run: () => void options.turnLimit.save(id, entry.minutes).catch((error) => view.report(problem(error))),
    })) },
    { kind: "separator", id: "sep-fork" },
    { id: "fork", label: t("teams.thread.fork"), run: () => void roomsApi.forkThread(channel.id, id).then((copy) => { reloadChannel(channel.id); (options.opened ?? ((next) => openThreadOf(view, channel, next)))(copy.conversationId); }, (error) => view.report(problem(error))) },
    ...(main ? [] : [
      { id: "archive", label: thread.archivedAt ? t("teams.thread.unarchive") : t("teams.thread.archive"), run: () => update({ archived: !thread.archivedAt }) },
      { kind: "separator", id: "sep-delete" } as const,
      { id: "delete", label: t("teams.thread.delete"), danger: true, run: () => void view.confirm({
        title: t("teams.thread.deleteTitle", { name: threadName(thread) }), body: t("teams.thread.deleteBody"), action: t("teams.thread.delete"), danger: true,
      }).then((yes) => { if (yes) void change(view, channel, async () => {
        await roomsApi.deleteThreads(channel.id, [id]);
        if (view.selected?.thread === id) openThreadOf(view, channel, channel.conversationId);
      }); }) },
    ]),
  ];
}
