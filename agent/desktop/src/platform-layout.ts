import { ipcRenderer } from "electron";

// Isolated preload for the website. It exposes no API to the page. Its only output is
// the visible rectangle reserved for local Chat by the current platform document.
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
    let bounds = null;
    if (/^\/chat\/?$/.test(location.pathname) && rect && rect.width > 0 && rect.height > 0) {
      const covered = [...document.querySelectorAll('dialog[open], [aria-modal="true"], [role="dialog"], [role="menu"], [data-exp-code-overlay], :popover-open')].some((node) => {
        const r = node.getBoundingClientRect();
        return r.width > 0 && r.height > 0 && r.left < rect.right && r.right > rect.left && r.top < rect.bottom && r.bottom > rect.top;
      });
      if (!covered) bounds = { x: rect.left, y: rect.top, width: rect.width, height: rect.height };
    }
    const preference = document.documentElement?.dataset.theme;
    const theme = preference === "dark" || preference === "light" ? preference : appearance.matches ? "dark" : "light";
    const key = JSON.stringify([bounds, theme]);
    if (key !== previous) { previous = key; ipcRenderer.send("platform:chat-layout", bounds, theme); }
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
