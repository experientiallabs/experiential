import { useSyncExternalStore } from "react";
import { Crosshair } from "lucide-react";
import type { CrewChat } from "../../../shared.js";
import { t } from "../locales/use-locale.js";
import { composerChips } from "../slots/composer.js";

/** A part of a bot's page the person picked, waiting in that chat's message box as a chip. */
export interface PagePick { id: string; chatKey: string; spot: boolean; text: string; drawing?: boolean }

let picks: PagePick[] = [];
const listeners = new Set<() => void>();
const set = (next: PagePick[]) => { picks = next; for (const listener of listeners) listener(); };
const keyOf = (chat: CrewChat) => `${chat.kind}:${chat.id}`;

/** Puts a pick into a chat's message box; it goes with the next message. At most four wait per chat. */
export function addPagePick(chat: CrewChat, pick: Omit<PagePick, "id" | "chatKey">): void {
  const chatKey = keyOf(chat);
  const mine = picks.filter((entry) => entry.chatKey === chatKey);
  const kept = mine.length >= 4 ? picks.filter((entry) => entry !== mine[0]) : picks;
  set([...kept, { ...pick, chatKey, id: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}` }]);
}
export const pagePicks = () => picks;
const drop = (id: string) => set(picks.filter((entry) => entry.id !== id));

composerChips.register({ id: "browser-picks", use: ({ chat }) => {
  const all = useSyncExternalStore((listener) => { listeners.add(listener); return () => { listeners.delete(listener); }; }, () => picks, () => picks);
  return all.filter((pick) => pick.chatKey === keyOf(chat)).map((pick) => ({
    key: `pick-${pick.id}`, label: pick.drawing ? t("browser.pick.drawing") : pick.spot ? t("browser.pick.spot") : t("browser.pick.area"), title: t("browser.pick.title"), text: pick.text,
    icon: <Crosshair size={12} aria-hidden="true" />, remove: () => drop(pick.id), sent: () => drop(pick.id),
  }));
} });
