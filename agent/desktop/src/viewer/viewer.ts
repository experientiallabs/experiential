import RFB from "@novnc/novnc";

/**
 * The private desktop viewer: one desktop (or two side by side) over the app's loopback relay. It
 * runs in its own sandboxed window with no Node and no preload; everything it needs is in its address:
 * names and view-only in the query, relay tokens and VNC passwords in the fragment (cleared at once).
 */
interface Pane {
  name: string;
  token: string;
  password: string;
  rfb: RFB | null;
  state: "connecting" | "live" | "disconnected" | "failed";
  detail: string;
  control: boolean;
  root: HTMLElement;
  screen: HTMLElement;
  status: HTMLElement;
  take: HTMLButtonElement;
}

const XK = { Tab: 0xff09, Escape: 0xff1b, Return: 0xff0d, BackSpace: 0xff08 } as const;
/** The X keysym of one character: Latin-1 as is, anything else as Unicode. */
export function keysymOf(character: string): number {
  if (character === "\n") return XK.Return;
  if (character === "\t") return XK.Tab;
  const code = character.codePointAt(0) ?? 0;
  return (code >= 0x20 && code <= 0x7e) || (code >= 0xa0 && code <= 0xff) ? code : 0x01000000 | code;
}

function element<K extends keyof HTMLElementTagNameMap>(tag: K, props: Omit<Partial<HTMLElementTagNameMap[K]>, "dataset"> & { dataset?: Record<string, string> } = {} as never, ...children: (Node | string)[]): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  const { dataset, ...rest } = props;
  Object.assign(node, rest);
  for (const [key, value] of Object.entries(dataset ?? {})) node.dataset[key] = value;
  node.append(...children);
  return node;
}
const button = (label: string, onClick: () => void, extra: Omit<Partial<HTMLButtonElement>, "dataset"> = {}) =>
  element("button", { type: "button", className: "button sm", textContent: label, onclick: onClick, ...extra });

/** A button that opens a small panel under it; Escape or a press outside closes it. */
function popover(label: string, panel: HTMLElement): { root: HTMLElement; close: () => void } {
  panel.classList.add("viewer-pop");
  panel.hidden = true;
  const toggle = button(`${label} \u25BE`, () => { panel.hidden = !panel.hidden; toggle.setAttribute("aria-expanded", String(!panel.hidden)); }, { ariaHasPopup: "true", ariaExpanded: "false" });
  const close = () => { panel.hidden = true; toggle.setAttribute("aria-expanded", "false"); };
  const root = element("span", { className: "viewer-anchor" }, toggle, panel);
  document.addEventListener("pointerdown", (event) => { if (!root.contains(event.target as Node)) close(); }, true);
  document.addEventListener("keydown", (event) => { if (event.key === "Escape" && !panel.hidden) { close(); toggle.focus(); } });
  return { root, close };
}

const query = new URLSearchParams(location.search);
const fragment = new URLSearchParams(location.hash.slice(1));
history.replaceState(null, "", `${location.pathname}${location.search}`);
const names = query.getAll("name");
const viewOnly = query.getAll("view_only");
const tokens = fragment.getAll("token");
const passwords = fragment.getAll("password");
const app = document.getElementById("viewer")!;

const stateWords: Record<Pane["state"], string> = { connecting: "Connecting", live: "Live", disconnected: "Disconnected", failed: "Couldn't connect" };
let panes: Pane[] = [];
let clipboardText = "";

function render(pane: Pane): void {
  const words = pane.state === "live" ? (pane.control ? "You're in control" : "Live, watch only") : stateWords[pane.state];
  pane.status.textContent = pane.detail ? `${words}: ${pane.detail}` : words;
  pane.root.dataset.state = pane.state;
  pane.root.toggleAttribute("data-control", pane.control);
  pane.take.textContent = pane.control ? "Hand control back" : "Take control";
  pane.take.disabled = pane.state !== "live";
  controls.dataset.live = String(panes.some((entry) => entry.state === "live"));
  reconnect.hidden = panes.every((entry) => entry.state === "live" || entry.state === "connecting");
}

/** The pane keys and text go to: the one in control, else the only one. */
const active = (): Pane | undefined => panes.find((pane) => pane.control) ?? (panes.length === 1 ? panes[0] : undefined);

function setControl(pane: Pane, on: boolean): void {
  for (const other of panes) {
    other.control = other === pane ? on : false;
    if (other.rfb) other.rfb.viewOnly = !other.control;
    render(other);
  }
  if (on) pane.rfb?.focus();
}

function connect(pane: Pane): void {
  pane.rfb?.disconnect();
  pane.screen.replaceChildren();
  pane.state = "connecting"; pane.detail = "";
  render(pane);
  const rfb = new RFB(pane.screen, `ws://${location.host}/relay/${pane.token}`, { credentials: { password: pane.password }, wsProtocols: ["binary"], shared: true });
  rfb.scaleViewport = true;
  rfb.resizeSession = false;
  rfb.focusOnClick = true;
  rfb.background = "transparent";
  rfb.viewOnly = !pane.control;
  rfb.addEventListener("connect", () => { pane.state = "live"; pane.detail = ""; render(pane); });
  rfb.addEventListener("disconnect", (event) => {
    const clean = (event as CustomEvent<{ clean: boolean }>).detail?.clean;
    if (pane.state !== "failed") { pane.state = "disconnected"; pane.detail = clean ? "" : "the connection dropped"; }
    render(pane);
  });
  rfb.addEventListener("securityfailure", (event) => { pane.state = "failed"; pane.detail = (event as CustomEvent<{ reason?: string }>).detail?.reason || "the password was refused"; render(pane); });
  rfb.addEventListener("credentialsrequired", () => rfb.sendCredentials({ password: pane.password }));
  rfb.addEventListener("clipboard", (event) => { clipboardText = (event as CustomEvent<{ text: string }>).detail.text; clipboardArea.value = clipboardText; });
  pane.rfb = rfb;
}

// Controls: one bar for the window. Keys and text go to the pane in control.
const textInput = element("input", { type: "text", className: "viewer-input", placeholder: "Text to type on the desktop", ariaLabel: "Text to type on the desktop" });
function sendText(): void {
  const pane = active();
  const text = textInput.value;
  if (!pane?.rfb || pane.state !== "live" || !text) return;
  if (!pane.control) setControl(pane, true);
  for (const character of text) pane.rfb.sendKey(keysymOf(character), null);
  textInput.value = "";
  pane.rfb.focus();
}
textInput.addEventListener("keydown", (event) => { if (event.key === "Enter") { event.preventDefault(); sendText(); } });
const key = (keysym: number) => () => { const pane = active(); if (pane?.rfb && pane.state === "live") { if (!pane.control) setControl(pane, true); pane.rfb.sendKey(keysym, null); pane.rfb.focus(); } };

const clipboardArea = element("textarea", { className: "viewer-clipboard-text", readOnly: true, rows: 4, placeholder: "Text copied on the desktop appears here.", ariaLabel: "Desktop clipboard" });
const clipboard = popover("Clipboard", element("div", { role: "dialog", ariaLabel: "Clipboard" },
  clipboardArea,
  element("div", { className: "viewer-row" },
    button("Copy to this Mac", () => void navigator.clipboard.writeText(clipboardArea.value).catch(() => {})),
    button("Paste typed text", () => { const pane = active(); if (pane?.rfb && textInput.value) { pane.rfb.clipboardPasteFrom(textInput.value); textInput.value = ""; } }))));
const keyItem = (label: string, run: () => void) => button(label, () => { keys.close(); run(); }, { role: "menuitem", className: "viewer-item" });
const keys = popover("Keys", element("div", { role: "menu", ariaLabel: "Keys" },
  keyItem("Tab", key(XK.Tab)), keyItem("Escape", key(XK.Escape)), keyItem("Ctrl-Alt-Del", () => { const pane = active(); pane?.rfb?.sendCtrlAltDel(); })));
const fullscreen = button("Full screen", () => void (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => {}));
document.addEventListener("fullscreenchange", () => { fullscreen.textContent = document.fullscreenElement ? "Exit full screen" : "Full screen"; });
const showControls = button("Show controls", () => { document.body.removeAttribute("data-bare"); }, { className: "button sm viewer-show" });
const reconnect = button("Reconnect", () => { for (const pane of panes) if (pane.state !== "live") connect(pane); }, { className: "button sm viewer-reconnect" });

const controls = element("header", { className: "viewer-bar", ariaLabel: "Viewer controls" },
  textInput,
  button("Send text", sendText),
  keys.root,
  clipboard.root,
  element("span", { className: "viewer-grow" }),
  reconnect,
  fullscreen,
  button("Hide controls", () => document.body.setAttribute("data-bare", ""), { className: "button sm ghost" }),
);

if (!tokens.length || tokens.length !== passwords.length || tokens.length > 2) {
  app.append(element("p", { className: "viewer-invalid", role: "alert", textContent: "This viewer link is not valid. Open the desktop again from the bot's Screen tab." }));
} else {
  const grid = element("div", { className: "viewer-panes", dataset: { count: String(tokens.length) } });
  panes = tokens.map((token, index) => {
    const name = names[index] ?? "Private desktop";
    const status = element("span", { className: "viewer-status", role: "status" });
    const screen = element("div", { className: "viewer-screen" });
    const root = element("section", { className: "viewer-pane", ariaLabel: name });
    const pane: Pane = { name, token, password: passwords[index]!, rfb: null, state: "connecting", detail: "", control: tokens.length === 1 && viewOnly[index] !== "1", root, screen, status,
      take: button("Take control", () => setControl(pane, !pane.control), { className: "button sm" }) };
    root.append(element("div", { className: "viewer-pane-head" }, element("strong", { textContent: name }), status, element("span", { className: "viewer-grow" }), pane.take), screen);
    grid.append(root);
    return pane;
  });
  document.title = panes.length > 1 ? "Two private desktops" : panes[0]!.name;
  app.append(controls, grid, showControls);
  for (const pane of panes) connect(pane);
}
