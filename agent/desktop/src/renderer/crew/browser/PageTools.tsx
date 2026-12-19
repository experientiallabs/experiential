import { useEffect, useRef, useState } from "react";
import type { ImageAction, ImageAtPoint } from "../../../main/crew/browser/api.js";
import { Menu } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { browserApi } from "./state.js";

export type ImageMenuAt = ImageAtPoint & { x: number; y: number };

/** The menu of an image of the page, at the pointer: copy, save into the bot's folder, open in a new tab. */
export function ImageMenu({ at, close, run }: { at: ImageMenuAt; close: () => void; run: (action: ImageAction) => void }) {
  const t = useT();
  return <Menu label={t("browser.image.label")} anchor={{ x: at.x, y: at.y }} close={close} entries={[
    { id: "copy", label: t("browser.image.copy"), run: () => run("copy") },
    { id: "save", label: t("browser.image.save"), run: () => run("save") },
    { id: "open", label: t("browser.image.open"), run: () => run("open") },
  ]} />;
}

/**
 * Whether something is drawn over the page area that the native page (drawn above the app) must not
 * cover: a menu, or a dialog other than the one the area itself is in.
 */
const covered = (element: HTMLElement) => document.visibilityState === "hidden" || !!document.querySelector("[role=menu]")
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
