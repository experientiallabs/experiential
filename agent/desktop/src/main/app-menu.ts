import type { MenuItemConstructorOptions } from "electron";
import { translate, type LocaleCode } from "../renderer/crew/locales/index.js";

/** What the application menu needs from the app: its name, Crew's own menus, and the actions its items run. */
export interface AppMenuInput {
  platform: NodeJS.Platform;
  locale: LocaleCode;
  appTitle: string;
  /** Crew's "Crew" submenu and its View items, already in the window's language. */
  crew?: { crew: MenuItemConstructorOptions; view: MenuItemConstructorOptions[] };
  /** Open at Login, when this install can be opened at login (Crew, packaged builds). */
  openAtLogin?: { checked: boolean; set(on: boolean): void };
  /** "Point at something", while the native helper's pointing is on (Crew). */
  pointAtSomething?: () => void;
  /** Reload and the developer tools are for development builds only. */
  development: boolean;
  settings(): void;
  importSetup(): void;
  exportSetup(): void;
}

/**
 * The application menu, every label in the window's language: on macOS the app menu (About, Settings,
 * Open at Login, Hide, Hide Others, Show All, Quit), File, Edit (with Paste and Match Style and Delete),
 * Crew, View and Window (Minimize, Zoom, Bring All to Front). Pure: index.ts builds the Menu from it and
 * builds it again when the language changes.
 */
export function appMenuTemplate(input: AppMenuInput): MenuItemConstructorOptions[] {
  const text = (key: string, vars?: Record<string, string>) => translate(input.locale, key, vars);
  const mac = input.platform === "darwin";
  const name = { name: input.appTitle };
  const settings: MenuItemConstructorOptions = { id: "settings", label: text("appmenu.settings"), accelerator: "CmdOrCtrl+,", click: input.settings };
  const setup: MenuItemConstructorOptions[] = [
    { id: "setup-import", label: text("appmenu.import"), click: input.importSetup },
    { id: "setup-export", label: text("appmenu.export"), click: input.exportSetup },
  ];
  const login: MenuItemConstructorOptions[] = input.openAtLogin
    ? [{ id: "open-at-login", label: text("appmenu.openAtLogin"), type: "checkbox", checked: input.openAtLogin.checked, click: (item) => input.openAtLogin!.set(item.checked) }] : [];
  const app: MenuItemConstructorOptions[] = mac ? [{ label: input.appTitle, submenu: [
    { role: "about", label: text("appmenu.about", name) },
    { type: "separator" }, settings, ...login,
    { type: "separator" },
    { role: "hide", label: text("appmenu.hide", name) }, { role: "hideOthers", label: text("appmenu.hideOthers") }, { role: "unhide", label: text("appmenu.showAll") },
    { type: "separator" },
    { role: "quit", label: text("appmenu.quit", name) },
  ] }] : [];
  const file: MenuItemConstructorOptions = { label: text("appmenu.file"), submenu: mac
    ? [...setup, { type: "separator" }, { role: "close", label: text("appmenu.closeWindow") }]
    : [...setup, { type: "separator" }, settings, ...login, { type: "separator" }, { role: "close", label: text("appmenu.closeWindow") }, { role: "quit", label: text("appmenu.quit", name) }] };
  const edit: MenuItemConstructorOptions = { label: text("appmenu.edit"), submenu: [
    { role: "undo", label: text("appmenu.undo") }, { role: "redo", label: text("appmenu.redo") },
    { type: "separator" },
    { role: "cut", label: text("appearance.menu.cut") }, { role: "copy", label: text("appearance.menu.copy") }, { role: "paste", label: text("appearance.menu.paste") },
    { role: "pasteAndMatchStyle", label: text("appmenu.pasteMatch") }, { role: "delete", label: text("appmenu.delete") },
    { role: "selectAll", label: text("appearance.menu.selectAll") },
  ] };
  const view: MenuItemConstructorOptions = { label: text("appmenu.view"), submenu: [
    ...input.crew?.view ?? [],
    ...input.development ? [{ role: "reload", label: text("appmenu.reload") }, { role: "forceReload", label: text("appmenu.forceReload") }, { role: "toggleDevTools", label: text("appmenu.devTools") }, { type: "separator" }] as MenuItemConstructorOptions[] : [],
    { role: "resetZoom", label: text("appmenu.actualSize") }, { role: "zoomIn", label: text("appmenu.zoomIn") }, { role: "zoomOut", label: text("appmenu.zoomOut") },
    { type: "separator" },
    { role: "togglefullscreen", label: text("appmenu.fullScreen") },
  ] };
  const windowMenu: MenuItemConstructorOptions = { role: "windowMenu", label: text("appmenu.window"), submenu: [
    { role: "minimize", label: text("appmenu.minimize") }, { role: "zoom", label: text("appmenu.zoom") },
    ...mac ? [{ type: "separator" }, { role: "front", label: text("appmenu.front") }] as MenuItemConstructorOptions[] : [{ role: "close", label: text("appmenu.closeWindow") }] as MenuItemConstructorOptions[],
  ] };
  const crew = input.crew && input.pointAtSomething && Array.isArray(input.crew.crew.submenu)
    ? { ...input.crew.crew, submenu: [...input.crew.crew.submenu, { type: "separator" }, { id: "point-at-something", label: text("shell2.point.menu"), click: input.pointAtSomething }] as MenuItemConstructorOptions[] }
    : input.crew?.crew;
  return [...app, file, edit, ...crew ? [crew] : [], view, windowMenu];
}
