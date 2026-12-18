import { Fragment, useEffect, useRef } from "react";
import { SettingsGroup, SettingsRow } from "../../../components/SettingsSections.js";
import { useT } from "../../locales/use-locale.js";
import { closeSettingsSheet, commandKey, isMac, shortcutsOpen, tourRequests } from "./store.js";

type Key = "command" | "shift" | "enter" | "escape" | "," | "/" | "Y";
/** The app's keyboard shortcuts, as the cheat sheet lists them. */
export const shortcuts: readonly { id: string; label: string; keys: readonly Key[] }[] = [
  { id: "settings", label: "tour.shortcut.settings", keys: ["command", ","] },
  { id: "notifications", label: "tour.shortcut.notifications", keys: ["command", "shift", "Y"] },
  { id: "help", label: "tour.shortcut.help", keys: ["command", "/"] },
  { id: "send", label: "tour.shortcut.send", keys: ["enter"] },
  { id: "newline", label: "tour.shortcut.newline", keys: ["shift", "enter"] },
  { id: "close", label: "tour.shortcut.close", keys: ["escape"] },
];

function Keys({ keys }: { keys: readonly Key[] }) {
  const t = useT();
  const mac = isMac();
  const name = (key: Key) => {
    switch (key) {
      case "command": return mac ? "\u2318" : t("tour.key.ctrl");
      case "shift": return mac ? "\u21e7" : t("tour.key.shift");
      case "enter": return t("tour.key.enter");
      case "escape": return t("tour.key.escape");
      default: return key;
    }
  };
  return <span className="inbox-keys">{keys.map((key, index) => <Fragment key={index}><kbd>{name(key)}</kbd></Fragment>)}</span>;
}

function ShortcutList() {
  const t = useT();
  return <dl className="inbox-shortcuts">{shortcuts.map((entry) => <div key={entry.id}><dt>{t(entry.label)}</dt><dd><Keys keys={entry.keys} /></dd></div>)}</dl>;
}

/** Settings, Help: replay the tour, and the keyboard shortcuts. */
export function HelpSettings() {
  const t = useT();
  return <>
    <SettingsGroup>
      <SettingsRow title={t("tour.replayTitle")} description={t("tour.replayHint")}>
        <button type="button" className="button" onClick={() => tourRequests.set(tourRequests.get() + 1)}>{t("tour.replay")}</button>
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title={t("tour.shortcuts")}>
      <ShortcutList />
    </SettingsGroup>
  </>;
}

/** Cmd/Ctrl+/ shows the shortcuts anywhere in the window. */
export function ShortcutsDialog() {
  const open = shortcutsOpen.use();
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!commandKey(event) || event.altKey || (event.key !== "/" && event.code !== "Slash")) return;
      event.preventDefault();
      if (!shortcutsOpen.get()) closeSettingsSheet();
      shortcutsOpen.set(!shortcutsOpen.get());
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return open ? <ShortcutsSheet close={() => shortcutsOpen.set(false)} /> : null;
}

function ShortcutsSheet({ close }: { close: () => void }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    if (element && !element.open) element.showModal();
    return () => { if (element?.open) element.close(); };
  }, []);
  return <dialog ref={dialog} className="crew-dialog inbox-shortcuts-dialog" aria-labelledby="inbox-shortcuts-title"
    onCancel={(event) => { event.preventDefault(); close(); }}
    onClick={(event) => { if (event.target === event.currentTarget) close(); }}>
    <header><h2 id="inbox-shortcuts-title">{t("tour.shortcuts")}</h2></header>
    <ShortcutList />
    <footer><button type="button" className="button" autoFocus onClick={close}>{t("inbox.close")}</button></footer>
  </dialog>;
}
