import { useEffect, useRef, useState, type DragEvent } from "react";
import { ChevronDown, ChevronRight, X } from "lucide-react";
import type { Department } from "../../../../crew-departments.js";
import { useT } from "../../locales/use-locale.js";
import { useDepartments } from "../departments/store.js";
import type { FinderFolder, Snapshot } from "./api.js";
import { hasSkills } from "./finder-drop.js";

/** Bots dragged out of the Finder's sidebar carry their ids under this type. */
export const BOT_DRAG = "application/x-crew-bot";
export const hasBots = (transfer: DataTransfer | null) => !!transfer && [...transfer.types].includes(BOT_DRAG);
/** How long a drag rests on a closed department before it opens. */
export const SPRING_OPEN_MS = 450;

/** How many of the library's skills each department grants. */
export function grantedCounts(snapshot: Snapshot | null): Record<string, number> {
  if (!snapshot) return {};
  const library = new Set(snapshot.items.filter((item) => item.location === "library").map((item) => item.name));
  return Object.fromEntries(Object.entries(snapshot.grants ?? {}).map(([id, names]) => [id, names.filter((name) => library.has(name)).length]));
}

/**
 * The Finder's Departments group: each department with how many skills it grants; open, its bots.
 * A department takes dropped skills (granted to its bots) and dropped bots (moved into it); the
 * group's heading takes a bot out of its department.
 */
export function FinderDepartments({ snapshot, folders, location, go, grantSkills, moveBot }: {
  snapshot: Snapshot | null; folders: FinderFolder[]; location: string; go: (location: string) => void;
  grantSkills: (keys: string[], department: Department) => void;
  moveBot: (botId: string, department: Department | null) => void;
}) {
  const t = useT();
  const { list } = useDepartments();
  const [open, setOpen] = useState<ReadonlySet<string>>(new Set());
  const [over, setOver] = useState<string | null>(null);
  const spring = useRef<{ id: string; timer: ReturnType<typeof setTimeout> } | null>(null);
  useEffect(() => () => { if (spring.current) clearTimeout(spring.current.timer); }, []);
  if (!list.length) return null;
  const counts = grantedCounts(snapshot);
  const toggle = (id: string) => setOpen((current) => { const next = new Set(current); if (!next.delete(id)) next.add(id); return next; });
  const stopSpring = () => { if (spring.current) { clearTimeout(spring.current.timer); spring.current = null; } };
  const dragOver = (event: DragEvent, department: Department) => {
    if (!hasSkills(event.dataTransfer) && !hasBots(event.dataTransfer)) return;
    event.preventDefault();
    setOver(department.id);
    if (!open.has(department.id) && spring.current?.id !== department.id) {
      stopSpring();
      spring.current = { id: department.id, timer: setTimeout(() => { spring.current = null; setOpen((current) => new Set(current).add(department.id)); }, SPRING_OPEN_MS) };
    }
  };
  const drop = (event: DragEvent, department: Department | null) => {
    event.preventDefault(); event.stopPropagation(); stopSpring(); setOver(null);
    if (hasBots(event.dataTransfer)) moveBot(event.dataTransfer.getData(BOT_DRAG), department);
    else if (department && hasSkills(event.dataTransfer)) grantSkills(JSON.parse(event.dataTransfer.getData("application/x-crew-skills")) as string[], department);
  };
  return <section aria-label={t("depts.finder.group")}>
    <h2 className="skill-finder-group" data-over={over === "" ? "" : undefined}
      onDragOver={(event) => { if (hasBots(event.dataTransfer)) { event.preventDefault(); setOver(""); } }}
      onDragLeave={() => setOver(null)} onDrop={(event) => drop(event, null)}>{t("depts.finder.group")}</h2>
    {list.map((department) => {
      const expanded = open.has(department.id);
      const bots = department.botIds.flatMap((id) => folders.filter((folder) => folder.botId === id));
      return <div key={department.id} className="skill-finder-department">
        <button type="button" className="skill-finder-place" aria-expanded={expanded} data-over={over === department.id ? "" : undefined}
          aria-label={t("depts.finder.row", { department: department.name, count: counts[department.id] ?? 0 })}
          onClick={() => toggle(department.id)} onDragOver={(event) => dragOver(event, department)}
          onDragLeave={() => { stopSpring(); setOver(null); }} onDrop={(event) => drop(event, department)}>
          {expanded ? <ChevronDown size={12} aria-hidden="true" /> : <ChevronRight size={12} aria-hidden="true" />}
          <span className="truncate">{department.name}</span><span className="skill-finder-place-count">{counts[department.id] ?? 0}</span>
        </button>
        {expanded && (bots.length ? bots.map((folder) => <button key={folder.location} type="button" className="skill-finder-place skill-finder-member" draggable
          aria-current={location === folder.location ? "page" : undefined} onClick={() => go(folder.location)}
          onDragStart={(event) => { event.dataTransfer.setData(BOT_DRAG, folder.botId!); event.dataTransfer.effectAllowed = "move"; }}>
          <span className="truncate">{folder.label}</span><span className="skill-finder-place-count">{folder.count}</span>
        </button>) : <p className="skill-finder-member-empty">{t("depts.finder.noBots")}</p>)}
      </div>;
    })}
  </section>;
}

/** A library skill's departments: "every bot in these departments gets it", as removable chips. */
export function DepartmentsPicker({ name, grants, setGrant }: { name: string; grants: Record<string, string[]>; setGrant: (departmentId: string, granted: boolean) => void }) {
  const t = useT();
  const { list } = useDepartments();
  if (!list.length) return null;
  const chosen = list.filter((department) => (grants[department.id] ?? []).includes(name));
  const rest = list.filter((department) => !chosen.includes(department));
  return <section aria-label={t("depts.picker.title")}>
    <h3>{t("depts.picker.title")}</h3>
    <p className="text-xs text-muted">{chosen.length ? t("depts.picker.hint") : t("depts.picker.none")}</p>
    {chosen.length > 0 && <div className="skill-finder-chips">
      {chosen.map((department) => <span key={department.id} className="skill-finder-chip">{department.name}
        <button type="button" aria-label={t("depts.picker.remove", { department: department.name })} onClick={() => setGrant(department.id, false)}><X size={11} /></button></span>)}
    </div>}
    {rest.length > 0 && <select className="skills-select mt-2" aria-label={t("depts.picker.add")} value="" onChange={(event) => { if (event.target.value) setGrant(event.target.value, true); }}>
      <option value="">{t("depts.picker.add")}</option>
      {rest.map((department) => <option key={department.id} value={department.id}>{department.name}</option>)}
    </select>}
  </section>;
}
