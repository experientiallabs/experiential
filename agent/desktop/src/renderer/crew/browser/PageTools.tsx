import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { Puzzle } from "lucide-react";
import type { ExtensionInfo, ImageAction, ImageAtPoint } from "../../../main/crew/browser/api.js";
import { MenuItem, Popover } from "./Menu.js";
import { t, useT } from "../locales/use-locale.js";
import { browserApi } from "./state.js";

const pageLabel = (kind: ExtensionInfo["pages"][number]["kind"]): string => kind === "popup" ? t("browser.tools.popup") : kind === "options" ? t("browser.tools.options") : t("browser.tools.open");

/** The extensions list, loaded when the menu opens. */
function ExtensionList({ botId, close, report }: { botId: string; close: () => void; report: (problem: string) => void }) {
  useT();
  const [list, setList] = useState<ExtensionInfo[] | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => { void browserApi.extensions(botId).then(setList, (error: Error) => setProblem(error.message)); }, [botId]);
  if (problem) return <p className="bb-note px-2 py-1" role="alert">{problem}</p>;
  if (!list) return <p className="bb-note px-2 py-1">{t("browser.tools.looking")}</p>;
  if (!list.length) return <p className="bb-note px-2 py-1">{t("browser.tools.none")}</p>;
  const open = (id: string, path: string) => { close(); void browserApi.openExtension(botId, id, path).catch((error: Error) => report(error.message)); };
  return <>{list.map((extension, index) => <div key={extension.id} role="group" aria-label={extension.name}>
    {index > 0 && <hr />}
    <div className="bb-menu-label bb-menu-label-row"><span className="min-w-0 flex-1 truncate">{extension.name}</span>{extension.version && <span>{extension.version}</span>}</div>
    {extension.pages.length ? extension.pages.map((page) => <MenuItem key={`${page.kind}-${page.path}`} onSelect={() => open(extension.id, page.path)}>{page.kind === "page" ? t("browser.tools.openPath", { path: page.path }) : pageLabel(page.kind)}</MenuItem>)
      : <MenuItem disabled onSelect={() => {}}>{t("browser.tools.noPage")}</MenuItem>}
  </div>)}</>;
}

/** The extensions of the bot's browser profile, with the pages a person can open in a new tab. */
export function ExtensionsMenu({ botId, disabled, report }: { botId: string; disabled: boolean; report: (problem: string) => void }) {
  useT();
  return <Popover label={t("browser.tools.extensions")} icon={<Puzzle size={14} />} disabled={disabled}>{(close) => <ExtensionList botId={botId} close={close} report={report} />}</Popover>;
}

export type ImageMenuAt = ImageAtPoint & { x: number; y: number };

/** The menu of an image of the page, at the pointer: copy, save into the bot's folder, open in a new tab. */
export function ImageMenu({ at, close, run }: { at: ImageMenuAt; close: () => void; run: (action: ImageAction) => void }) {
  useT();
  const menu = useRef<HTMLDivElement>(null);
  const [place, setPlace] = useState({ left: at.x, top: at.y });
  useLayoutEffect(() => {
    const box = menu.current?.getBoundingClientRect();
    if (box) setPlace({ left: Math.max(8, Math.min(at.x, window.innerWidth - box.width - 8)), top: Math.max(8, Math.min(at.y, window.innerHeight - box.height - 8)) });
    menu.current?.querySelector<HTMLElement>("[role=menuitem]")?.focus();
  }, [at.x, at.y]);
  useEffect(() => {
    const outside = (event: PointerEvent) => { if (!menu.current?.contains(event.target as Node)) close(); };
    const escape = (event: globalThis.KeyboardEvent) => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); close(); } };
    document.addEventListener("pointerdown", outside, true);
    document.addEventListener("keydown", escape, true);
    window.addEventListener("blur", close);
    return () => { document.removeEventListener("pointerdown", outside, true); document.removeEventListener("keydown", escape, true); window.removeEventListener("blur", close); };
  }, [close]);
  const keys = (event: KeyboardEvent) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    const items = [...menu.current!.querySelectorAll<HTMLElement>("[role=menuitem]")];
    const index = items.indexOf(document.activeElement as HTMLElement);
    items[(index + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length]?.focus();
  };
  return <div ref={menu} className="bb-menu bb-image-menu" role="menu" aria-label={t("browser.image.label")} style={{ position: "fixed", ...place }} onKeyDown={keys}>
    <MenuItem onSelect={() => run("copy")}>{t("browser.image.copy")}</MenuItem>
    <MenuItem onSelect={() => run("save")}>{t("browser.image.save")}</MenuItem>
    <MenuItem onSelect={() => run("open")}>{t("browser.image.open")}</MenuItem>
  </div>;
}

/**
 * Whether something is drawn over the page area that the native page (drawn above the app) must not
 * cover: a menu, or a dialog other than the one the area itself is in.
 */
const covered = (element: HTMLElement) => document.visibilityState === "hidden" || !!document.querySelector(".bb-menu, [role=menu]")
  || [...document.querySelectorAll("dialog[open]")].some((dialog) => !dialog.contains(element));

/** The part of an element that its scrolling ancestors and the window show, in window CSS pixels. */
function visibleBox(element: HTMLElement): { x: number; y: number; width: number; height: number } | null {
  const box = element.getBoundingClientRect();
  let left = box.left, top = box.top, right = box.right, bottom = box.bottom;
  for (let parent = element.parentElement; parent; parent = parent.parentElement) {
    const style = getComputedStyle(parent);
    if (style.overflowX === "visible" && style.overflowY === "visible") continue;
    const clip = parent.getBoundingClientRect();
    left = Math.max(left, clip.left); top = Math.max(top, clip.top); right = Math.min(right, clip.right); bottom = Math.min(bottom, clip.bottom);
  }
  left = Math.max(left, 0); top = Math.max(top, 0); right = Math.min(right, window.innerWidth); bottom = Math.min(bottom, window.innerHeight);
  // A page scrolled partly out of view would show its top in the wrong place: show it only whole.
  if (right - left < box.width - 1 || bottom - top < box.height - 1) return null;
  return { x: box.left, y: box.top, width: box.width, height: box.height };
}

/**
 * The area the native page is placed over. It reports its place to the host as it moves or resizes,
 * and hides the native page while it is covered, scrolled out of view or gone.
 */
export function NativeArea({ botId, mode, label }: { botId: string; mode: "panel" | "max"; label: string }) {
  const area = useRef<HTMLDivElement>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    const element = area.current;
    if (!element) return;
    let frame = 0;
    let last = "";
    const send = () => {
      frame = 0;
      const box = covered(element) ? null : visibleBox(element);
      const key = JSON.stringify(box && { x: Math.round(box.x), y: Math.round(box.y), width: Math.round(box.width), height: Math.round(box.height) });
      if (key === last) return;
      last = key;
      void browserApi.pane(botId, box).then(() => setProblem(""), (error: Error) => setProblem(error.message));
    };
    const schedule = () => { if (!frame) frame = requestAnimationFrame(send); };
    const resize = new ResizeObserver(schedule);
    resize.observe(element);
    resize.observe(document.body);
    const mutations = new MutationObserver(schedule);
    mutations.observe(document.body, { subtree: true, childList: true, attributes: true, attributeFilter: ["open", "class", "style"] });
    window.addEventListener("scroll", schedule, true);
    window.addEventListener("resize", schedule);
    document.addEventListener("visibilitychange", schedule);
    schedule();
    return () => {
      cancelAnimationFrame(frame);
      resize.disconnect(); mutations.disconnect();
      window.removeEventListener("scroll", schedule, true);
      window.removeEventListener("resize", schedule);
      document.removeEventListener("visibilitychange", schedule);
      void browserApi.pane(botId, null).catch(() => {});
    };
  }, [botId]);
  return <div ref={area} className="bb-native" data-mode={mode} role="img" aria-label={label}>
    {problem && <p className="bb-problem" role="alert">{problem}</p>}
  </div>;
}
