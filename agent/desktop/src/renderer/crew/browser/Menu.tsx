import { useEffect, useState } from "react";
import { MoreHorizontal } from "lucide-react";
import { PAGE_SIZES, ZOOM_LEVELS, type ExtensionInfo, type PanelState } from "../../../main/crew/browser/api.js";
import { Button, Dialog, IconButton, Menu, useMenu, type MenuEntry } from "../../ui/index.js";
import { t, useT } from "../locales/use-locale.js";
import { browserApi } from "./state.js";

export interface MenuActions {
  typeText(): void;
  typeSecret(): void;
  point(): void;
  importSignIn(): void;
  popOut: { open: boolean; toggle(): void };
  maximize: { open: boolean; toggle(): void };
  fullScreen(): void;
  reconnect(): void;
  restart(): void;
  exportSteps: (() => void) | null;
  setSize(size: PanelState["size"]): void;
  openExtension(id: string, path: string): void;
}

const pageLabel = (kind: ExtensionInfo["pages"][number]["kind"]): string => kind === "popup" ? t("browser.tools.popup") : kind === "options" ? t("browser.tools.options") : t("browser.tools.open");

/** The profile's extensions as a submenu: a heading per extension, then the pages a person can open. */
function extensionEntries(list: ExtensionInfo[] | null | "failed", open: (id: string, path: string) => void): MenuEntry[] {
  if (list === "failed") return [{ id: "failed", label: t("computer.browser.extensionsFailed"), disabled: true }];
  if (!list) return [{ id: "looking", label: t("browser.tools.looking"), disabled: true }];
  if (!list.length) return [{ id: "none", label: t("browser.tools.none"), disabled: true }];
  return list.flatMap((extension): MenuEntry[] => [
    { kind: "heading", id: `h-${extension.id}`, label: extension.name },
    ...(extension.pages.length ? extension.pages.map((page): MenuEntry => ({ id: `${extension.id}-${page.kind}-${page.path}`, label: page.kind === "page" ? t("browser.tools.openPath", { path: page.path }) : pageLabel(page.kind), run: () => open(extension.id, page.path) }))
      : [{ id: `${extension.id}-none`, label: t("browser.tools.noPage"), disabled: true }]),
  ]);
}

/**
 * The browser's one "..." menu, about eight rows: typing, pointing, sign-ins, the views, then View
 * (page size and zoom), Extensions and More (recovery and files) as submenus.
 */
export function MoreMenu({ botId, state, holds, actions }: { botId: string; state: PanelState | null; holds: boolean; actions: MenuActions }) {
  const t = useT();
  const menu = useMenu();
  const [extensions, setExtensions] = useState<ExtensionInfo[] | null | "failed">(null);
  const open = menu.anchor !== null;
  useEffect(() => {
    if (!open) return;
    setExtensions(null);
    void browserApi.extensions(botId).then(setExtensions, (error: Error) => { console.warn("[browser] extensions failed", error); setExtensions("failed"); });
  }, [open, botId]);
  const zoom = state?.zoom ?? 1;
  const levels = ZOOM_LEVELS as readonly number[];
  const index = levels.indexOf(zoom);
  const setZoom = (value: number | undefined) => { if (value !== undefined) void browserApi.setZoom(botId, value).catch(() => {}); };
  const running = state?.status === "running";
  const entries: MenuEntry[] = [
    { id: "type", label: t("browser.menu.typeText"), disabled: !running, run: actions.typeText },
    { id: "secret", label: t("browser.menu.typeSecret"), disabled: !running, run: actions.typeSecret },
    { id: "point", label: t("browser.menu.point"), disabled: !running, run: actions.point },
    { id: "import", label: t("browser.menu.import"), run: actions.importSignIn },
    { kind: "separator", id: "s1" },
    { id: "pop", label: actions.popOut.open ? t("browser.menu.closeFloating") : t("computer.browser.popOut"), run: actions.popOut.toggle },
    { id: "full", label: t("computer.browser.fullScreen"), run: actions.fullScreen },
    { kind: "separator", id: "s2" },
    { id: "view", label: t("computer.browser.view"), submenu: [
      { kind: "heading", id: "size", label: t("browser.menu.pageSize") },
      ...PAGE_SIZES.map((size): MenuEntry => ({ id: `size-${size.id}`, label: t(`browser.menu.size.${size.id}`), checked: (state?.size ?? "desktop") === size.id, disabled: !running, run: () => actions.setSize(size.id) })),
      { kind: "separator", id: "z" },
      { id: "zoom-in", label: t("browser.menu.zoomIn"), shortcut: `${Math.round(zoom * 100)}%`, disabled: !holds || index >= levels.length - 1, hint: holds ? undefined : t("browser.menu.takeToZoom"), run: () => setZoom(levels[index + 1]) },
      { id: "zoom-out", label: t("browser.menu.zoomOut"), disabled: !holds || index <= 0, run: () => setZoom(levels[index - 1]) },
      { id: "zoom-reset", label: t("browser.menu.resetZoom"), disabled: !holds || zoom === 1, run: () => setZoom(1) },
    ] },
    { id: "extensions", label: t("browser.tools.extensions"), disabled: !running, submenu: extensionEntries(extensions, actions.openExtension) },
    { id: "more", label: t("computer.browser.more"), submenu: [
      { id: "reconnect", label: t("browser.menu.reconnect"), run: actions.reconnect },
      { id: "restart", label: t("browser.menu.restart"), run: actions.restart },
      ...(actions.exportSteps ? [{ id: "export", label: t("browser.menu.export"), run: actions.exportSteps }] : []),
      { id: "downloads", label: t("browser.menu.downloads"), run: () => void browserApi.openFolder(botId) },
    ] },
  ];
  return <>
    <IconButton label={t("browser.menu.more")} icon={<MoreHorizontal size={16} />} aria-haspopup="menu" aria-expanded={open} onClick={(event) => menu.toggle(event.currentTarget)} />
    {menu.anchor && <Menu label={t("browser.menu.more")} anchor={menu.anchor} close={menu.close} align="end" entries={entries} />}
  </>;
}

/** A small dialog with one field: typed text, or a password or code that never leaves the page. */
export function TypeDialog({ secret, close, send }: { secret: boolean; close: () => void; send: (text: string) => Promise<void> }) {
  const t = useT();
  const [value, setValue] = useState("");
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  async function submit() {
    if (!value) return;
    setBusy(true); setProblem("");
    try { await send(value); setValue(""); close(); } catch (error) { setProblem((error as Error).message); setBusy(false); }
  }
  const title = secret ? t("browser.type.secretTitle") : t("browser.type.title");
  return <Dialog title={title} onClose={close} onSubmit={() => void submit()} dirty={!!value}
    footer={<><Button onClick={close}>{t("common.cancel")}</Button><Button type="submit" variant="primary" disabled={!value || busy}>{t("browser.type.submit")}</Button></>}>
    {secret ? <input className="bb-input" type="password" autoComplete="off" aria-label={t("browser.type.secretLabel")} value={value} onChange={(event) => setValue(event.target.value)} />
      : <textarea className="bb-input" aria-label={t("browser.type.label")} placeholder={t("browser.type.placeholder")} rows={4} value={value} onChange={(event) => setValue(event.target.value)} />}
    {secret && <p className="bb-note mt-2">{t("browser.type.secretNote")}</p>}
    {problem && <p role="alert" className="bb-problem mt-2">{problem}</p>}
  </Dialog>;
}
