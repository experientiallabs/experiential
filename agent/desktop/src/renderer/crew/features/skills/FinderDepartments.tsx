import { X } from "lucide-react";
import { Select } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { useDepartments } from "../departments/store.js";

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
    {rest.length > 0 && <Select className="mt-2" label={t("depts.picker.add")} value={null} placeholder={t("depts.picker.add")} onChange={(id) => setGrant(id, true)}
      options={rest.map((department) => ({ value: department.id, label: department.name }))} />}
  </section>;
}
