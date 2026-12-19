import { useState } from "react";
import { departmentFolderPath } from "../../../../crew-departments.js";
import type { FilesApi } from "../../../../main/crew-features/files-types.js";
import { useT } from "../../locales/use-locale.js";
import { useDepartments } from "../departments/store.js";
import { crewFeature } from "../../view.js";
import { Select } from "../../../ui/index.js";

const api = crewFeature<FilesApi>("files");

/** Which part of the team files the page shows: all of it, or one department's folder. */
export interface FilesScopeState {
  /** The department whose folder holds the open folder, or null for the whole team folder. */
  departmentId: string | null;
  options: { id: string; name: string }[];
  choose(id: string | null): void;
  /** The empty folder line for a department's own folder. */
  emptyText: string | undefined;
  busy: boolean;
}

export function useFilesScope(folder: string, goFolder: (folder: string) => void, report: (problem: string) => void): FilesScopeState {
  const t = useT();
  const { list } = useDepartments();
  const [busy, setBusy] = useState(false);
  const inside = (path: string) => folder === path || folder.startsWith(`${path}/`);
  const current = list.find((entry) => inside(departmentFolderPath(entry.name))) ?? null;
  return {
    departmentId: current?.id ?? null,
    options: list.map((entry) => ({ id: entry.id, name: entry.name })),
    busy,
    emptyText: current && folder === departmentFolderPath(current.name) ? t("depts.files.empty", { department: current.name }) : undefined,
    choose(id) {
      if (!id) { goFolder(""); return; }
      setBusy(true);
      // The department's folder is made on first use, so a new department starts with an empty one.
      void api.departmentFolder(id).then(goFolder, (error: Error) => report(error.message)).finally(() => setBusy(false));
    },
  };
}

/** The "Files scope" selector: All Organization or one department; hidden while there are no departments. */
export function FilesScope({ scope }: { scope: FilesScopeState }) {
  const t = useT();
  if (!scope.options.length) return null;
  return <Select className="files-scope" label={t("depts.files.scope")} value={scope.departmentId ?? ""} disabled={scope.busy}
    onChange={(value) => scope.choose(value || null)}
    options={[{ value: "", label: t("depts.files.scopeAll") }, ...scope.options.map((option) => ({ value: option.id, label: option.name }))]} />;
}
