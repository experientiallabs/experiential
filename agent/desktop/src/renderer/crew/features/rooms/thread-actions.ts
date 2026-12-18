import type { CrewChannel } from "../../../../shared.js";
import type { RoomThread } from "../../../../crew-rooms.js";
import type { MenuAction } from "../../ChatMenu.js";
import type { CrewView } from "../../slots/types.js";
import { threadName } from "./model.js";
import { reloadChannel, roomsApi } from "./store.js";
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
  { label: "Default", minutes: null }, { label: "30 min", minutes: 30 }, { label: "1 hour", minutes: 60 }, { label: "2 hours", minutes: 120 },
];

/**
 * A thread's menu: pin, rename, close or reopen, time per turn, fork, archive and delete. `rename`
 * starts the inline rename of whoever shows the menu; `opened` gets a forked copy's id.
 */
export function threadActions(view: CrewView, channel: CrewChannel, thread: RoomThread & { main?: boolean; firstLine?: string }, options: {
  rename?: () => void; opened?: (conversationId: string) => void; defaultMinutes: number; turnLimit: TurnLimitControl;
}): MenuAction[] {
  const id = thread.conversationId;
  const update = (next: Parameters<typeof roomsApi.updateThread>[2]) => void change(view, channel, () => roomsApi.updateThread(channel.id, id, next));
  const main = thread.main ?? id === channel.conversationId;
  return [
    { id: "pin", label: thread.pinned ? "Unpin" : "Pin", run: () => update({ pinned: !thread.pinned }) },
    ...(options.rename ? [{ id: "rename", label: "Rename", run: options.rename }] : []),
    { id: "close", label: thread.closedAt ? "Reopen" : "Close thread", run: () => update({ closed: !thread.closedAt }) },
    ...LIMITS.map((limit, index): MenuAction => ({
      id: `limit-${limit.minutes ?? "default"}`, separated: index === 0,
      label: `Time per turn: ${limit.minutes === null ? `Default (${options.defaultMinutes} min)` : limit.label}${options.turnLimit.current(id) === limit.minutes ? " (current)" : ""}`,
      run: () => void options.turnLimit.save(id, limit.minutes).catch((error) => view.report(problem(error))),
    })),
    { id: "fork", label: "Fork thread", separated: true, run: () => void roomsApi.forkThread(channel.id, id).then((copy) => { reloadChannel(channel.id); (options.opened ?? ((next) => openThreadOf(view, channel, next)))(copy.conversationId); }, (error) => view.report(problem(error))) },
    ...(main ? [] : [
      { id: "archive", label: thread.archivedAt ? "Unarchive" : "Archive", run: () => update({ archived: !thread.archivedAt }) },
      { id: "delete", label: "Delete thread", danger: true, separated: true, run: () => void view.confirm({
        title: `Delete “${threadName(thread)}”?`, body: "This permanently deletes the thread and its messages. The channel and its other threads are kept.", action: "Delete thread", danger: true,
      }).then((yes) => { if (yes) void change(view, channel, async () => {
        await roomsApi.deleteThreads(channel.id, [id]);
        if (view.selected?.thread === id) openThreadOf(view, channel, channel.conversationId);
      }); }) },
    ]),
  ];
}
