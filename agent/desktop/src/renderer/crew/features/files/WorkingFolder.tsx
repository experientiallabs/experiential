import { useCallback, useEffect, useState, type MouseEvent } from "react";
import type { CrewChat } from "../../../../shared.js";
import type { FilesApi, FilesFolderInfo } from "../../../../main/crew-features/files-types.js";
import { Menu, rectOf, type MenuEntry, type Rect } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { useT } from "../../locales/use-locale.js";

const api = crewFeature<FilesApi>("files");

/** The last two parts of a path: enough to recognize a folder in a narrow panel. */
export function shortPath(path: string): string {
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts.length > 2 ? `…/${parts.slice(-2).join("/")}` : path;
}
const folderName = (path: string) => path.split(/[\\/]/).filter(Boolean).at(-1) ?? path;

/** Where a bot or channel works: its private folder or one of the person's, with Change and Show in folder. */
export function WorkingFolder({ chat, view, working }: { chat: CrewChat; view: CrewView; working: boolean }) {
  const t = useT();
  const [info, setInfo] = useState<FilesFolderInfo | null>(null);
  const [menu, setMenu] = useState<Rect | null>(null);
  const [busy, setBusy] = useState(false);
  const load = useCallback(() => void api.folderInfo(chat).then(setInfo, (error: Error) => view.report(error.message)), [chat.kind, chat.id]);
  useEffect(load, [load]);
  const close = useCallback(() => setMenu(null), []);

  async function move(folder: { kind: "private" } | { kind: "project"; path: string }) {
    setBusy(true);
    try {
      if (!await api.confirmFolder(chat, folder)) return;
      await window.desktop.crew.setFolder(chat, folder);
      await api.folderChanged(chat, folder);
      await view.refresh();
      load();
    } catch (error) { view.report((error as Error).message); }
    finally { setBusy(false); }
  }
  async function choose() {
    const path = await api.pickFolder().catch((error: Error) => { view.report(error.message); return null; });
    if (path) await move({ kind: "project", path });
  }
  const recent = info?.recent ?? [];
  const actions: MenuEntry[] = [
    ...recent.map((path) => ({ id: `recent-${path}`, label: folderName(path), hint: shortPath(path), run: () => void move({ kind: "project", path }) })),
    ...(recent.length ? [{ kind: "separator" as const, id: "choose-separator" }] : []),
    { id: "choose", label: t("knowledge.files.chooseFolder"), run: () => void choose() },
    ...(info?.kind === "project" ? [{ id: "private", label: t("knowledge.files.usePrivate"), run: () => void move({ kind: "private" }) }] : []),
  ];
  // With nothing to pick between, Change opens the folder picker directly instead of a one-item menu.
  const open = (event: MouseEvent<HTMLButtonElement>) => {
    if (actions.length === 1) void choose();
    else setMenu(rectOf(event.currentTarget));
  };
  const root = `${chat.kind}:${chat.id}` as const;
  return <section className="files-folder" aria-label={t("knowledge.files.workingFolder")}>
    <div className="files-folder-copy">
      <strong>{t("knowledge.files.workingFolder")}</strong>
      <span className="files-meta truncate" title={info?.path}>{!info ? t("knowledge.loading") : info.kind === "private" ? t("knowledge.files.privateFolder") : shortPath(info.path)}</span>
    </div>
    <div className="files-links">
      <button type="button" aria-haspopup={actions.length > 1 ? "menu" : undefined} disabled={busy || working} title={working ? t("knowledge.files.waitFinish") : undefined} onClick={open}>{t("knowledge.files.change")}</button>
      <button type="button" onClick={() => void api.reveal(root, null).catch((error: Error) => view.report(error.message))}>{t("knowledge.files.reveal")}</button>
    </div>
    {menu && <Menu label={t("knowledge.files.workingFolder")} anchor={menu} entries={actions} close={close} />}
  </section>;
}
