import { useCallback, useEffect, useState, type MouseEvent } from "react";
import type { CrewChat } from "../../../../shared.js";
import type { FilesApi, FilesFolderInfo } from "../../../../main/crew-features/files-types.js";
import { ChatMenu, type MenuAction } from "../../ChatMenu.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";

const api = crewFeature<FilesApi>("files");

/** The last two parts of a path: enough to recognize a folder in a narrow panel. */
export function shortPath(path: string): string {
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts.length > 2 ? `…/${parts.slice(-2).join("/")}` : path;
}
const folderName = (path: string) => path.split(/[\\/]/).filter(Boolean).at(-1) ?? path;

/** Where a bot or channel works: its private folder or one of the person's, with Change and Show in folder. */
export function WorkingFolder({ chat, view, working }: { chat: CrewChat; view: CrewView; working: boolean }) {
  const [info, setInfo] = useState<FilesFolderInfo | null>(null);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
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
  const actions: MenuAction[] = [
    ...(info?.recent ?? []).map((path) => ({ id: `recent-${path}`, label: folderName(path), run: () => void move({ kind: "project", path }) })),
    { id: "choose", label: "Choose a folder...", separated: (info?.recent.length ?? 0) > 0, run: () => void choose() },
    ...(info?.kind === "project" ? [{ id: "private", label: "Use a private folder", run: () => void move({ kind: "private" }) }] : []),
  ];
  const open = (event: MouseEvent<HTMLButtonElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    setMenu({ x: box.left, y: box.bottom + 4 });
  };
  const root = `${chat.kind}:${chat.id}` as const;
  return <section className="files-folder" aria-label="Working folder">
    <div className="files-folder-copy">
      <strong>Working folder</strong>
      <span className="files-meta truncate" title={info?.path}>{!info ? "Loading..." : info.kind === "private" ? "Its own private folder" : shortPath(info.path)}</span>
    </div>
    <div className="files-links">
      <button type="button" aria-haspopup="menu" disabled={busy || working} title={working ? "Wait until it finishes" : undefined} onClick={open}>Change...</button>
      <button type="button" onClick={() => void api.reveal(root, null).catch((error: Error) => view.report(error.message))}>Show in folder</button>
    </div>
    {menu && <ChatMenu label="Working folder" at={menu} actions={actions} close={close} />}
  </section>;
}
