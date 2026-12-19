import { useRef, useState, type KeyboardEvent } from "react";
import type { CrewBot, CrewChat, CrewThreadFolder } from "../../../shared.js";
import { Button, Dialog } from "../../ui/index.js";
import { useCrewShell } from "../shell.js";
import { useT } from "../locales/use-locale.js";
import { DEFAULT_FOLDER_ICON, FOLDER_ICONS, FOLDER_NAME_MAX, folderIconName } from "./folders.js";
import { FolderIcon } from "./FolderIcon.js";

export interface FolderDialogProps {
  bot: CrewBot;
  /** The folder to edit; null makes a new one. */
  folder: CrewThreadFolder | null;
  /** A thread the new folder receives once saved. */
  file?: CrewChat;
  close(): void;
}

/** Folder settings: name, one of twelve icons and, for an existing folder, Delete. */
export function FolderDialog({ bot, folder, file, close }: FolderDialogProps) {
  const t = useT();
  const shell = useCrewShell();
  const [name, setName] = useState(folder?.name ?? "");
  const [icon, setIcon] = useState(folder ? folderIconName(folder.icon) : DEFAULT_FOLDER_ICON);
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const icons = useRef<HTMLDivElement>(null);
  const title = folder ? t("shellui.folders.settings") : t("shellui.folders.new");

  async function act(action: () => Promise<unknown>) {
    setBusy(true);
    try { await shell.run(action); } finally { setBusy(false); close(); }
  }
  function submit() {
    const trimmed = name.trim();
    if (!trimmed) return;
    void act(async () => {
      const saved = await window.desktop.crew.saveFolder(bot.id, { ...(folder ? { id: folder.id } : {}), name: trimmed, icon });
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
  return <Dialog title={title} onClose={() => { if (!busy) close(); }} onSubmit={submit} dirty={name.trim() !== (folder?.name ?? "")} closeLabel={t("crew.editor.close")}
    footer={<>
      <Button onClick={close}>{t("common.cancel")}</Button>
      <Button type="submit" variant="primary" disabled={busy || !name.trim()}>{folder ? t("common.save") : t("shellui.folders.create")}</Button>
    </>}>
    <div className="crew-fields">
      <label className="crew-field"><span>{t("shellui.settings.row.name")}</span>
        <input value={name} maxLength={FOLDER_NAME_MAX} required onChange={(event) => setName(event.target.value)} /></label>
      <div className="crew-field"><span id="crew-folder-icon">{t("shellui.folders.icon")}</span>
        <div ref={icons} className="crew-sb-icons" role="radiogroup" aria-labelledby="crew-folder-icon" onKeyDown={iconKeys}>
          {FOLDER_ICONS.map((choice) => <button key={choice} type="button" role="radio" aria-checked={icon === choice} aria-label={t(`shellui.folders.icon.${choice}`)}
            title={t(`shellui.folders.icon.${choice}`)} tabIndex={icon === choice ? 0 : -1} onClick={() => setIcon(choice)}><FolderIcon icon={choice} size={16} /></button>)}
        </div>
      </div>
      {folder && (confirming
        ? <div className="crew-sb-folder-delete">
          <Button variant="danger" disabled={busy} onClick={() => void act(() => window.desktop.crew.removeFolder(bot.id, folder.id))}>{t("shellui.folders.deleteKeep")}</Button>
          <Button onClick={() => setConfirming(false)}>{t("shellui.folders.keep")}</Button>
        </div>
        : <button type="button" className="crew-sb-folder-delete-link" onClick={() => setConfirming(true)}>{t("shellui.folders.delete")}</button>)}
    </div>
  </Dialog>;
}
