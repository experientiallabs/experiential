import { Fragment, useState, type DragEvent, type ReactNode } from "react";
import { Plus, X } from "lucide-react";
import type { FinderFolder } from "./api.js";
import { hasFiles, hasSkills } from "./finder-drop.js";
import { BOT_DRAG } from "./FinderDepartments.js";
import { useT } from "../../locales/use-locale.js";

const GROUPS: { id: FinderFolder["group"]; title: string }[] = [
  { id: "library", title: "knowledge.skills.sidebar.library" }, { id: "bots", title: "knowledge.skills.sidebar.bots" },
  { id: "channels", title: "knowledge.skills.sidebar.channels" }, { id: "locations", title: "knowledge.skills.sidebar.locations" },
];

/** The Finder's places: the library and built-ins, each bot and channel, and folders on this computer. Writable ones take drops. */
export function FinderSidebar({ folders, location, go, drop, unlink, link, departments }: {
  folders: FinderFolder[]; location: string; go: (location: string) => void;
  /** The Departments group, after the library. */
  departments?: ReactNode;
  drop: (event: DragEvent, to: string) => void; unlink: (location: string) => void; link: () => void;
}) {
  const t = useT();
  const [over, setOver] = useState<string | null>(null);
  return <nav className="skill-finder-sidebar" aria-label={t("knowledge.skills.sidebar.label")}>
    <button type="button" className="skill-finder-place" aria-current={location === "root" ? "page" : undefined} onClick={() => go("root")}>
      <span className="truncate">{t("knowledge.skills.finder.allFolders")}</span>
    </button>
    {GROUPS.map((group) => {
      const entries = folders.filter((folder) => folder.group === group.id);
      if (group.id === "bots" && departments) return <Fragment key="departments">{departments}{entries.length > 0 && section(group, entries)}</Fragment>;
      if (!entries.length && group.id !== "locations") return null;
      return section(group, entries);
    })}
  </nav>;
  function section(group: typeof GROUPS[number], entries: FinderFolder[]) {
      return <section key={group.id} aria-label={t(group.title)}>
        {group.id !== "library" && <h2 className="skill-finder-group">{t(group.title)}{group.id === "locations" && <button type="button" className="icon-button ml-auto" aria-label={t("knowledge.skills.sidebar.link")} title={t("knowledge.skills.sidebar.link")} onClick={link}><Plus size={13} /></button>}</h2>}
        {entries.map((folder) => <div key={folder.location} className="skill-finder-place-wrap group">
          <button type="button" className="skill-finder-place" aria-current={location === folder.location ? "page" : undefined} data-over={over === folder.location ? "" : undefined}
            title={folder.path} onClick={() => go(folder.location)} draggable={!!folder.botId}
            onDragStart={(event) => { if (folder.botId) { event.dataTransfer.setData(BOT_DRAG, folder.botId); event.dataTransfer.effectAllowed = "move"; } }}
            onDragOver={(event) => { if (!folder.readOnly && (hasSkills(event.dataTransfer) || hasFiles(event.dataTransfer))) { event.preventDefault(); setOver(folder.location); } }}
            onDragLeave={() => setOver(null)} onDrop={(event) => { setOver(null); drop(event, folder.location); }}>
            <span className="truncate">{folder.label}</span>{folder.count > 0 && <span className="skill-finder-place-count">{folder.count}</span>}
          </button>
          {folder.linked && <button type="button" className="icon-button skill-finder-unlink" aria-label={t("knowledge.skills.sidebar.unlink", { name: folder.label })} onClick={() => unlink(folder.location)}><X size={12} /></button>}
        </div>)}
        {group.id === "locations" && !entries.length && <p className="px-2 py-1 text-xs text-muted">{t("knowledge.skills.sidebar.none")}</p>}
      </section>;
  }
}
