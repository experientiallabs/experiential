import type { DepartmentTemplate } from "../../../../crew-departments.js";
import { departmentTemplate } from "../../../../crew-departments.js";
import type { Department } from "../../../../crew-departments.js";
import type { CrewView } from "../../slots/types.js";
import { defineSlot } from "../../slots/registry.js";
import { t as translate, useT } from "../../locales/use-locale.js";
import { Dialog } from "./dialogs.js";

/** What an exporter saves: the department's template, the department itself and the window (its roster). */
export interface TemplateSource { department: Department; view: CrewView }
/**
 * A way to save a department template. The lowest `order` is the default: the sharing feature's Crew
 * file (bots, skills and the department's channels), then this JSON file of profiles.
 */
export interface TemplateExporter { id: string; order?: number; label: string; export(template: DepartmentTemplate, source: TemplateSource): Promise<void> }
export const templateExporters = defineSlot<TemplateExporter>("department template exporter");

/** A file name for a template: its name in lowercase words. */
export function templateFileName(name: string): string {
  return `${name.normalize("NFKD").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "department"}.crew-department.json`;
}

templateExporters.register({
  id: "file", order: 200, get label() { return translate("teams.template.file"); },
  export: async (template) => {
    const url = URL.createObjectURL(new Blob([`${JSON.stringify(template, null, 2)}\n`], { type: "application/json" }));
    const link = Object.assign(document.createElement("a"), { href: url, download: templateFileName(template.name) });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },
});

/** "Save as template": the department and its bots' profiles, through the chosen exporter. */
export function SaveTemplate({ view, department }: { view: CrewView; department: Department }) {
  const t = useT();
  const template = departmentTemplate(department, view.roster.bots);
  const exporters = templateExporters.entries();
  let choice = exporters[0]?.id;
  return <Dialog title={t("teams.template.title", { name: department.name })} action={t("teams.template.save")} disabled={!exporters.length}
    submit={async () => { await exporters.find((entry) => entry.id === choice)?.export(template, { department, view }); }}>
    <p className="text-xs font-normal leading-5 text-muted">{t("teams.template.intro", { count: template.bots.length })}</p>
    {exporters.length > 1 && <div className="crew-members" role="radiogroup" aria-label={t("teams.template.saveAs")}>
      {exporters.map((entry, index) => <label key={entry.id}><input type="radio" name="exporter" defaultChecked={index === 0} onChange={() => { choice = entry.id; }} />
        <span className="flex-1">{entry.label}</span></label>)}
    </div>}
  </Dialog>;
}
