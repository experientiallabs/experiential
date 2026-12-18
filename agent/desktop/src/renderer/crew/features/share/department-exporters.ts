import type { Department } from "../../../../crew-departments.js";
import type { CrewRoster } from "../../../../shared.js";
import type { ExportTarget, ShareApi } from "../../../../main/crew-features/share.js";
import { templateExporters } from "../departments/templates.js";
import { t } from "../../locales/use-locale.js";
import { crewFeature } from "../../view.js";
import { openShare } from "./store.js";

const api = crewFeature<ShareApi>("share");

/**
 * A department as a team Crew file: its bots and the channels made only of them (its group chat
 * among them), so the import review reads back the same bots and channels.
 */
export function departmentExportTarget(department: Department, roster: Pick<CrewRoster, "bots" | "channels">): ExportTarget {
  const own = new Set(department.botIds.filter((id) => roster.bots.some((bot) => bot.id === id)));
  const channelIds = roster.channels.filter((channel) => [channel.leadId, ...channel.memberIds].every((id) => own.has(id))).map((channel) => channel.id);
  return { kind: "team", name: department.name, botIds: [...own], channelIds };
}

// The default way to save a department as a template: a Crew file on disk, then the in-app gallery.
templateExporters.register({
  id: "crew-file", order: 50, get label() { return t("departments.template.crewFile"); },
  export: async (_template, { department, view }) => { await api.saveFile(departmentExportTarget(department, view.roster)); },
});
templateExporters.register({
  id: "crew-gallery", order: 60, get label() { return t("departments.template.gallery"); },
  export: async (_template, { department, view }) => { await api.saveTemplate(departmentExportTarget(department, view.roster)); openShare({ kind: "gallery" }); },
});
