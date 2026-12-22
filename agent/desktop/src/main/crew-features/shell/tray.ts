import type { CrewChat } from "../../../shared.js";

/** What the tray or menu bar item shows: who works, who waits, and the app-wide switches. */
export interface TrayModel {
  working: Array<{ chat: CrewChat; name: string }>;
  unread: Array<{ chat: CrewChat; name: string }>;
  needsYou: number;
  pausedAll: boolean;
  keepAwake: boolean;
  openAtLogin: boolean;
  /** Open at login can be changed on this install (packaged builds). */
  loginSupported: boolean;
}
export type TrayAction =
  | { kind: "open" }
  | { kind: "chat"; chat: CrewChat }
  | { kind: "pause-all"; paused: boolean }
  | { kind: "stop-all" }
  | { kind: "keep-awake"; on: boolean }
  | { kind: "open-at-login"; on: boolean }
  | { kind: "settings" }
  | { kind: "quit" };
/** One menu row, independent of Electron so it can be tested. */
export type TrayItem =
  | { type: "separator" }
  | { type: "normal" | "checkbox"; label: string; enabled?: boolean; checked?: boolean; action?: TrayAction };

const MAX_ROWS = 6;

/** The tray menu, top to bottom. `t` translates a message key. */
export function trayMenu(model: TrayModel, t: (key: string, vars?: Record<string, string | number>) => string): TrayItem[] {
  const items: TrayItem[] = [{ type: "normal", label: t("tray.open"), action: { kind: "open" } }, { type: "separator" }];
  const status = model.pausedAll ? t("tray.allPaused")
    : model.working.length ? t("tray.working", { count: model.working.length })
    : model.needsYou ? t("tray.needsYou", { count: model.needsYou }) : t("tray.quiet");
  items.push({ type: "normal", label: status, enabled: false });
  const seen = new Set<string>();
  for (const [entry, key] of [...model.working.map((row) => [row, "tray.rowWorking"] as const), ...model.unread.map((row) => [row, "tray.rowUnread"] as const)]) {
    const id = `${entry.chat.kind}:${entry.chat.id}`;
    if (seen.has(id) || seen.size >= MAX_ROWS) continue;
    seen.add(id);
    items.push({ type: "normal", label: t(key, { name: entry.name }), action: { kind: "chat", chat: entry.chat } });
  }
  items.push({ type: "separator" },
    // Stop all work while anything runs: every turn stops, nothing is paused.
    ...model.working.length ? [{ type: "normal" as const, label: t("roster.stopAll"), action: { kind: "stop-all" as const } }] : [],
    { type: "normal", label: model.pausedAll ? t("tray.resumeAll") : t("tray.pauseAll"), action: { kind: "pause-all", paused: !model.pausedAll } },
    { type: "checkbox", label: t("tray.keepAwake"), checked: model.keepAwake, action: { kind: "keep-awake", on: !model.keepAwake } });
  if (model.loginSupported) items.push({ type: "checkbox", label: t("tray.openAtLogin"), checked: model.openAtLogin, action: { kind: "open-at-login", on: !model.openAtLogin } });
  items.push({ type: "separator" }, { type: "normal", label: t("tray.settings"), action: { kind: "settings" } }, { type: "normal", label: t("tray.quit"), action: { kind: "quit" } });
  return items;
}

/** The tray's hover text. */
export function trayTooltip(model: TrayModel, t: (key: string, vars?: Record<string, string | number>) => string): string {
  if (model.pausedAll) return t("tray.allPaused");
  if (model.working.length) return t("tray.working", { count: model.working.length });
  return t("tray.tooltip");
}
