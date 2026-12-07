import { ipcRenderer } from "electron";

// This sandboxed preload exposes no page API. It reports only the Chat region and
// its appearance, so the same native view can follow the live workspace layout.
type Area = { x: number; y: number; width: number; height: number };

function intersects(a: Area, b: DOMRect): boolean {
  return b.width > 0 && b.height > 0 && b.left < a.x + a.width && b.right > a.x && b.top < a.y + a.height && b.bottom > a.y;
}

// A sidebar popup can extend into Chat. Give it the space it needs and keep
// the largest remaining rectangle usable, including the local composer.
function besidePopup(area: Area, popup: DOMRect): Area {
  if (!intersects(area, popup)) return area;
  const right = area.x + area.width, bottom = area.y + area.height;
  const choices: Area[] = [
    { ...area, width: Math.max(0, popup.left - area.x) },
    { ...area, x: popup.right, width: Math.max(0, right - popup.right) },
    { ...area, height: Math.max(0, popup.top - area.y) },
    { ...area, y: popup.bottom, height: Math.max(0, bottom - popup.bottom) },
  ];
  return choices.reduce((best, next) => next.width * next.height > best.width * best.height ? next : best);
}

// The platform publishes these tokens as a hex color or a light-dark() hex pair.
// Only concrete colors cross into the local view. Unsupported values use its bundled palette.
function colorToken(styles: CSSStyleDeclaration, name: string, dark: boolean): string | null {
  const value = styles.getPropertyValue(name).trim();
  if (/^#[a-f\d]{6}$/i.test(value)) return value;
  const pair = /^light-dark\(\s*(#[a-f\d]{6})\s*,\s*(#[a-f\d]{6})\s*\)$/i.exec(value);
  return pair?.[dark ? 2 : 1] ?? null;
}

const origin = process.argv.find((arg) => arg.startsWith("--exp-platform-origin="))?.slice("--exp-platform-origin=".length);
if (window.top === window && location.origin === origin) {
  let outlet: Element | null = null;
  let watching = false;
  let frame = 0;
  let previous = "";
  const appearance = window.matchMedia("(prefers-color-scheme: dark)");
  const resize = new ResizeObserver(schedule);
  const mutations = new MutationObserver(schedule);
  function schedule() {
    if (!frame) frame = requestAnimationFrame(measure);
  }
  function measure() {
    frame = 0;
    const next = document.querySelector("[data-exp-code-chat-outlet]");
    if (next !== outlet) {
      resize.disconnect();
      outlet = next;
      if (outlet) resize.observe(outlet);
    }
    const rect = outlet?.getBoundingClientRect();
    let bounds: Area | null = null;
    if (/^\/chat\/?$/.test(location.pathname) && rect && rect.width > 0 && rect.height > 0) {
      bounds = { x: rect.left, y: rect.top, width: rect.width, height: rect.height };
      for (const node of document.querySelectorAll('dialog[open], [aria-modal="true"], [role="dialog"], [role="menu"], [role="tooltip"], [data-exp-code-overlay], :popover-open')) {
        const popup = node.getBoundingClientRect();
        if (!popup.width || !popup.height || !node.checkVisibility({ visibilityProperty: true, opacityProperty: true })) continue;
        if (node.matches('dialog:modal, [aria-modal="true"]')) { bounds = null; break; }
        bounds = besidePopup(bounds, popup);
      }
    }
    const preference = document.documentElement?.dataset.theme;
    const theme = preference === "dark" || preference === "light" ? preference : appearance.matches ? "dark" : "light";
    const styles = getComputedStyle(document.documentElement);
    const colors = { theme, accent: colorToken(styles, "--accent", theme === "dark"), danger: colorToken(styles, "--danger", theme === "dark") };
    const key = JSON.stringify([bounds, colors]);
    if (key !== previous) { previous = key; ipcRenderer.send("platform:chat-layout", bounds, colors); }
  }
  function synchronize() {
    const chat = /^\/chat\/?$/.test(location.pathname);
    if (chat && !watching && document.documentElement) {
      watching = true;
      mutations.observe(document.documentElement, { subtree: true, childList: true, attributes: true });
      appearance.addEventListener("change", schedule);
      window.addEventListener("resize", schedule);
      window.addEventListener("scroll", schedule, true);
    } else if (!chat && watching) {
      watching = false;
      mutations.disconnect();
      resize.disconnect();
      outlet = null;
      appearance.removeEventListener("change", schedule);
      window.removeEventListener("resize", schedule);
      window.removeEventListener("scroll", schedule, true);
    }
    previous = "";
    schedule();
  }
  ipcRenderer.on("platform:measure", synchronize);
  window.addEventListener("DOMContentLoaded", synchronize, { once: true });
}
