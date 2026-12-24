import { useCallback, useRef, useState } from "react";
import { Plus } from "lucide-react";
import { ChatMenu, type MenuAction } from "../ChatMenu.js";
import { isMac, useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { useT } from "../locales/use-locale.js";
import { newItems } from "../slots/workspace.js";
import { shortcutKeys } from "../palette/shortcuts.js";
import { exposed, useDiscovery } from "../discovery/store.js";
import { newItemShows } from "../discovery/gates.js";
import { rectOf, type Rect } from "../../ui/position.js";
import { NewChatPicker } from "./NewChat.js";

/** Feature items ordered this high are ways to bring things in (Import…): they sit with Templates, after the creates. */
const BRING_IN_ORDER = 80;
const keysOf = (id: Parameters<typeof shortcutKeys>[0]) => (shortcutKeys(id, isMac)[0] ?? []).join(isMac ? "" : "+") || undefined;

/**
 * The one "+" button: New bot, New channel, a thread with the open bot and what features create
 * (department, automation); then Templates, Import and Add a place; then archived bots.
 */
export function NewMenu({ archived }: { archived: number }) {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const button = useRef<HTMLButtonElement>(null);
  const [at, setAt] = useState<{ x: number; y: number } | null>(null);
  const [picking, setPicking] = useState<Rect | null>(null);
  // The menu closes on a press outside it; a press on this button then must not open it again.
  const closing = useRef(false);
  const close = useCallback(() => { setAt(null); button.current?.focus(); }, []);
  const bot = view.selected?.kind === "bot" ? view.bot : undefined;
  const discovery = useDiscovery();
  // A channel waits for a second bot, a department for a crew big enough to group (discovery/gates.ts).
  const features = newItems.entries().filter((item) => newItemShows(discovery, item.id) && !item.hidden?.()).map((item) => ({ order: item.order ?? 50, action: { id: item.id, label: item.label(), run: () => item.run(view) } }));
  const bringIn = features.filter((item) => item.order >= BRING_IN_ORDER).map((item) => item.action);
  const actions: MenuAction[] = [
    // New chat finds a bot or channel by name: there is something to find once there are two.
    ...(view.roster.bots.length + view.roster.channels.length > 1 ? [{ id: "chat", label: t("shell2.newChat.menu"), run: () => setPicking(rectOf(button.current!)) }] : []),
    { id: "bot", label: t("crew.sidebar.newBot"), shortcut: keysOf("new-bot"), run: shell.newBot },
    ...(exposed(discovery, "channels") ? [{ id: "channel", label: t("crew.sidebar.newChannel"), run: shell.newChannel }] : []),
    ...(bot ? [{ id: "thread", label: t("shellui.new.threadWith", { name: bot.name }), shortcut: keysOf("new-thread"), run: () => void shell.newThread(bot.id) }] : []),
    ...features.filter((item) => item.order < BRING_IN_ORDER).map((item) => item.action),
    // GP-43: the bot gallery says what it is; "Templates…" (the share feature's item) opens the one Templates page.
    { id: "gallery", label: t("sharing.menu.readyMadeBots"), separated: true, run: shell.openGallery },
    ...bringIn,
    ...(archived > 0 ? [{ id: "archived", label: t("shellui.new.archivedCount", { count: archived }), separated: true, run: shell.openArchived }] : []),
  ];
  return <>
    <button ref={button} className="icon-button crew-sb-new" aria-label={t("shellui.new.label")} title={t("shellui.new.label")} aria-haspopup="menu" aria-expanded={!!at}
      onPointerDown={() => { closing.current = !!at; }}
      onClick={() => { if (closing.current || at) { closing.current = false; return close(); } const box = button.current!.getBoundingClientRect(); setAt({ x: box.left, y: box.bottom + 4 }); }}>
      <Plus size={16} />
    </button>
    {at && <ChatMenu label={t("shellui.new.label")} at={at} actions={actions} close={close} />}
    {picking && <NewChatPicker anchor={picking} close={() => { setPicking(null); }} />}
  </>;
}
