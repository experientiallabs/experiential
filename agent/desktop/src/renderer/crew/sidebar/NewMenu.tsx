import { useCallback, useRef, useState } from "react";
import { Plus } from "lucide-react";
import { ChatMenu, type MenuAction } from "../ChatMenu.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { useT } from "../locales/use-locale.js";
import { newItems } from "../slots/workspace.js";
import { addPlace } from "../places/index.js";

/** The one "+" button: a thread, a bot, a channel, what features add (department, automation, import), ready-made bots and archived bots. */
export function NewMenu({ archived }: { archived: number }) {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const button = useRef<HTMLButtonElement>(null);
  const [at, setAt] = useState<{ x: number; y: number } | null>(null);
  // The menu closes on a press outside it; a press on this button then must not open it again.
  const closing = useRef(false);
  const close = useCallback(() => { setAt(null); button.current?.focus(); }, []);
  const bot = view.selected?.kind === "bot" ? view.bot : undefined;
  const actions: MenuAction[] = [
    ...(bot ? [{ id: "thread", label: t("shellui.new.threadWith", { name: bot.name }), run: () => void shell.newThread(bot.id) }] : []),
    { id: "bot", label: t("crew.sidebar.newBot"), separated: !!bot, run: shell.newBot },
    { id: "channel", label: t("crew.sidebar.newChannel"), run: shell.newChannel },
    ...newItems.entries().map((item) => ({ id: item.id, label: item.label(), run: () => item.run(view) })),
    { id: "place", label: t("ui.newPlace"), run: addPlace },
    { id: "gallery", label: t("shellui.gallery.title"), separated: true, run: shell.openGallery },
    ...(archived > 0 ? [{ id: "archived", label: t("shellui.new.archivedCount", { count: archived }), separated: true, run: shell.openArchived }] : []),
  ];
  return <>
    <button ref={button} className="icon-button crew-sb-new" aria-label={t("shellui.new.label")} title={t("shellui.new.label")} aria-haspopup="menu" aria-expanded={!!at}
      onPointerDown={() => { closing.current = !!at; }}
      onClick={() => { if (closing.current || at) { closing.current = false; return close(); } const box = button.current!.getBoundingClientRect(); setAt({ x: box.left, y: box.bottom + 4 }); }}>
      <Plus size={16} />
    </button>
    {at && <ChatMenu label={t("shellui.new.label")} at={at} actions={actions} close={close} />}
  </>;
}
