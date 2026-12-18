import { useEffect, useRef, type KeyboardEvent } from "react";

export interface MenuAction { id: string; label: string; danger?: boolean; separated?: boolean; run(): void }

/** A context menu at a point of the window. Escape, a click elsewhere or choosing an item closes it. */
export function ChatMenu({ label, at, actions, close }: { label: string; at: { x: number; y: number }; actions: MenuAction[]; close: () => void }) {
  const menu = useRef<HTMLDivElement>(null);
  useEffect(() => {
    menu.current?.querySelector<HTMLButtonElement>("button")?.focus();
    const away = (event: MouseEvent) => { if (!menu.current?.contains(event.target as Node)) close(); };
    window.addEventListener("mousedown", away);
    window.addEventListener("blur", close);
    return () => { window.removeEventListener("mousedown", away); window.removeEventListener("blur", close); };
  }, [close]);
  function navigate(event: KeyboardEvent<HTMLDivElement>) {
    const items = [...menu.current?.querySelectorAll<HTMLButtonElement>("button") ?? []];
    const index = items.indexOf(document.activeElement as HTMLButtonElement);
    const move = (next: number) => { event.preventDefault(); items[(next + items.length) % items.length]?.focus(); };
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); close(); }
    else if (event.key === "ArrowDown") move(index + 1);
    else if (event.key === "ArrowUp") move(index - 1);
    else if (event.key === "Home") move(0);
    else if (event.key === "End") move(items.length - 1);
    else if (event.key === "Tab") close();
  }
  // Keep the menu inside the window.
  const left = Math.min(at.x, window.innerWidth - 200), top = Math.min(at.y, window.innerHeight - 40 - actions.length * 30);
  return <div ref={menu} role="menu" aria-label={label} className="crew-menu" style={{ left: Math.max(4, left), top: Math.max(4, top), maxHeight: window.innerHeight - Math.max(4, top) - 4 }} onKeyDown={navigate}>
    {actions.map((action) => <div key={action.id}>
      {action.separated && <hr />}
      <button type="button" role="menuitem" data-danger={action.danger ? "" : undefined} onClick={() => { close(); action.run(); }}>{action.label}</button>
    </div>)}
  </div>;
}
