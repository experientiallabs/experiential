import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { ArrowLeft } from "lucide-react";
import { IconButton } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { cameFromWorkspace, claimPage, takeFromWorkspace, openWorkspace, pageMounted, useNewestPage, useWorkspaceOpen } from "./store.js";
import { pageShown } from "../features/navigation/history.js";

export interface ChatArea { left: number; top: number; width: number; height: number }

/** The chat area's box (window header included), so a page covers it and leaves the sidebar in place. */
export function useChatArea(): ChatArea | null {
  const [box, setBox] = useState<ChatArea | null>(null);
  useLayoutEffect(() => {
    const main = document.querySelector(".app-layout > main");
    if (!main) return;
    const measure = () => { const rect = main.getBoundingClientRect(); setBox({ left: rect.left, top: rect.top, width: rect.width, height: rect.height }); };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(main);
    window.addEventListener("resize", measure);
    return () => { observer.disconnect(); window.removeEventListener("resize", measure); };
  }, []);
  return box;
}

/** Whether a menu or dialog of the page has Escape first. */
const layeredNow = () => !!document.querySelector("dialog[open], [data-ui-menu]");

export interface PageShellProps {
  /** The page's name: the heading and the region's label. */
  title: string;
  /** The region's label when it says more than the title ("Board for Nova"). */
  label?: string;
  /** A short trailing note after the title (a work view's bot or channel). */
  titleNote?: ReactNode;
  /** Controls that narrow what the page shows (search, filters, a view switch), after the title. */
  tools?: ReactNode;
  /** The page's own actions (New, Import, Add), at the end of the header. */
  actions?: ReactNode;
  /** A line under the header across the page (a pause notice, a recording hint). */
  notice?: ReactNode;
  /** Closes the page. Back and Escape call it; Back then returns to the Workspace when the page came from there, Escape goes to the chat. */
  close: () => void;
  /** "content" reads in one centered 720px column; "full" gives the body the whole page (board, calendar, split views). */
  width?: "content" | "full";
  /** True while the page has its own layer open that takes Escape (a panel, a rename). */
  layered?: boolean;
  /** The body scrolls by itself unless the page manages its own scrolling regions (`scroll={false}`). */
  scroll?: boolean;
  bodyClassName?: string;
  /** The chat open under the page (`view.selected`, compared by value): opening another one from the sidebar leaves the page. */
  chat?: unknown;
  /** False for a page that belongs to one chat (a bot's work view): the sidebar keeps that chat selected. */
  inWorkspace?: boolean;
  children: ReactNode;
}

/**
 * The one frame of every Workspace page (Board, Automations, Files, Templates, ...): it covers the
 * chat area and leaves the sidebar, its 56px header holds Back, the title, the page's filters and its
 * actions, and its body scrolls under the header. Escape closes it (to the chat) unless a menu or dialog is open.
 */
export function PageShell({ title, label, titleNote, tools, actions, notice, close, width = "content", layered = false, scroll = true, bodyClassName, chat, inWorkspace = true, children }: PageShellProps) {
  const t = useT();
  const area = useChatArea();
  const page = useRef<HTMLElement>(null);
  const covered = useRef(layered);
  covered.current = layered;
  const closing = useRef(close);
  closing.current = close;
  const [fromWorkspace] = useState(cameFromWorkspace);
  const workspaceOpen = useWorkspaceOpen();
  const back = () => { const returning = fromWorkspace; closing.current(); if (returning) openWorkspace(); };
  useEffect(() => inWorkspace ? pageMounted() : undefined, [inWorkspace]);
  // Back and Forward know the page (the Workspace index is a launcher, not a place to return to).
  useEffect(() => inWorkspace ? pageShown(label ?? title, () => closing.current()) : undefined, []);
  // One page at a time: a page opened after this one closes it.
  const mine = useRef(0);
  const newest = useNewestPage();
  useLayoutEffect(() => { takeFromWorkspace(); mine.current = claimPage(); }, []);
  useEffect(() => { if (mine.current && newest > mine.current) closing.current(); }, [newest]);
  // Opening another chat from the sidebar or the palette leaves the page.
  const chatKey = chat ? JSON.stringify(chat) : "";
  const chatAtOpen = useRef(chatKey);
  useEffect(() => { if (chatKey !== chatAtOpen.current) closing.current(); }, [chatKey]);
  // So does opening the Workspace (the index itself mounts with it open).
  const wasOpen = useRef(workspaceOpen);
  useEffect(() => { if (workspaceOpen && !wasOpen.current) closing.current(); wasOpen.current = workspaceOpen; }, [workspaceOpen]);
  useEffect(() => { if (area && !page.current?.contains(document.activeElement)) page.current?.querySelector<HTMLElement>("h1")?.focus(); }, [area !== null]);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || covered.current || layeredNow()) return;
      // Escape leaves to the chat; Back (the button) steps back to the Workspace the page came from.
      event.preventDefault(); closing.current();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  if (!area) return null;
  return <section ref={page} className="crew-page" aria-label={label ?? title} style={area} data-width={width}>
    <header className="crew-page-head">
      <IconButton size={28} className="crew-page-back" label={t(fromWorkspace ? "ui.backToWorkspace" : "ui.backToChat")} icon={<ArrowLeft size={16} />} onClick={back} />
      <h1 tabIndex={-1}>{title}</h1>
      {titleNote && <span className="crew-page-note">{titleNote}</span>}
      {tools && <div className="crew-page-tools">{tools}</div>}
      {actions && <div className="crew-page-actions">{actions}</div>}
    </header>
    {notice}
    <div className={["crew-page-body", bodyClassName].filter(Boolean).join(" ")} data-scroll={scroll ? "" : undefined}>{children}</div>
  </section>;
}
