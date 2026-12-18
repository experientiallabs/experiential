import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { X } from "lucide-react";
import type { CrewBot, CrewChat, CrewThreadFolder } from "../../../shared.js";
import { useCrewShell } from "../shell.js";
import { useT } from "../locales/use-locale.js";
import { DEFAULT_FOLDER_ICON, FOLDER_ICONS, FOLDER_NAME_MAX, iconFrom } from "./folders.js";

export interface FolderDialogProps {
  bot: CrewBot;
  /** The folder to edit; null makes a new one. */
  folder: CrewThreadFolder | null;
  /** A thread the new folder receives once saved. */
  file?: CrewChat;
  close(): void;
}

/** Folder settings: name, icon (one of twelve or any one typed emoji) and, for an existing folder, Delete. */
export function FolderDialog({ bot, folder, file, close }: FolderDialogProps) {
  const t = useT();
  const shell = useCrewShell();
  const dialog = useRef<HTMLDialogElement>(null);
  const [name, setName] = useState(folder?.name ?? "");
  const [icon, setIcon] = useState(folder?.icon ?? DEFAULT_FOLDER_ICON);
  const [custom, setCustom] = useState(folder && !(FOLDER_ICONS as readonly string[]).includes(folder.icon) ? folder.icon : "");
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const icons = useRef<HTMLDivElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  const customIcon = iconFrom(custom);
  const title = folder ? t("shellui.folders.settings") : t("shellui.folders.new");

  async function act(action: () => Promise<unknown>) {
    setBusy(true);
    try { await shell.run(action); } finally { setBusy(false); dialog.current?.close(); }
  }
  function submit(event: FormEvent) {
    event.preventDefault();
    const trimmed = name.trim();
    if (!trimmed || (custom.trim() && !customIcon)) return;
    void act(async () => {
      const saved = await window.desktop.crew.saveFolder(bot.id, { ...(folder ? { id: folder.id } : {}), name: trimmed, icon: customIcon ?? icon });
      if (file) await window.desktop.crew.setThreadMeta(file, { folder: saved.id });
    });
  }
  function iconKeys(event: KeyboardEvent<HTMLDivElement>) {
    const buttons = [...icons.current?.querySelectorAll<HTMLButtonElement>("button") ?? []];
    const index = buttons.indexOf(document.activeElement as HTMLButtonElement);
    const step = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1 : event.key === "ArrowLeft" || event.key === "ArrowUp" ? -1 : 0;
    if (!step || index < 0) return;
    event.preventDefault();
    const next = buttons[(index + step + buttons.length) % buttons.length]!;
    next.focus(); next.click();
  }
  return <dialog ref={dialog} className="crew-dialog crew-sb-folder" aria-label={title} onClose={close} onCancel={(event) => { if (busy) event.preventDefault(); }}>
    <form onSubmit={submit}>
      <header><h2>{title}</h2><button type="button" className="icon-button ml-auto" aria-label={t("crew.editor.close")} onClick={() => dialog.current?.close()}><X size={16} /></button></header>
      <div className="crew-fields">
        <label className="crew-field"><span>{t("shellui.settings.row.name")}</span>
          <input value={name} maxLength={FOLDER_NAME_MAX} required autoFocus onChange={(event) => setName(event.target.value)} /></label>
        <div className="crew-field"><span id="crew-folder-icon">{t("shellui.folders.icon")}</span>
          <div ref={icons} className="crew-sb-icons" role="radiogroup" aria-labelledby="crew-folder-icon" onKeyDown={iconKeys}>
            {FOLDER_ICONS.map((choice) => {
              const checked = !customIcon && icon === choice;
              return <button key={choice} type="button" role="radio" aria-checked={checked} aria-label={t("shellui.folders.iconNamed", { icon: choice })} tabIndex={checked || (!!customIcon && choice === FOLDER_ICONS[0]) ? 0 : -1}
                onClick={() => { setIcon(choice); setCustom(""); }}>{choice}</button>;
            })}
          </div>
        </div>
        <label className="crew-field"><span>{t("shellui.folders.customIcon")}</span>
          <input value={custom} maxLength={64} aria-invalid={!!custom.trim() && !customIcon} onChange={(event) => setCustom(event.target.value)} /></label>
        {!!custom.trim() && !customIcon && <p role="alert" className="text-xs text-danger">{t("shellui.folders.oneEmoji")}</p>}
        {folder && (confirming
          ? <div className="crew-sb-folder-delete">
            <button type="button" className="button crew-sb-danger" disabled={busy} onClick={() => void act(() => window.desktop.crew.removeFolder(bot.id, folder.id))}>{t("shellui.folders.deleteKeep")}</button>
            <button type="button" className="button" onClick={() => setConfirming(false)}>{t("shellui.folders.keep")}</button>
          </div>
          : <button type="button" className="crew-sb-folder-delete-link" onClick={() => setConfirming(true)}>{t("shellui.folders.delete")}</button>)}
      </div>
      <footer>
        <button type="button" className="button" onClick={() => dialog.current?.close()}>{t("common.cancel")}</button>
        <button type="submit" className="button primary" disabled={busy || !name.trim() || (!!custom.trim() && !customIcon)}>{folder ? t("common.save") : t("shellui.folders.create")}</button>
      </footer>
    </form>
  </dialog>;
}
