import { useCallback, useState } from "react";
import { Network } from "lucide-react";
import { chatMenuItems } from "../../slots/chat-menu.js";
import { overlays } from "../../slots/overlays.js";
import { paletteCommands } from "../../slots/palette.js";
import { botGroups, newItems, workspaceEntries } from "../../slots/workspace.js";
import type { CrewView } from "../../slots/types.js";
import { DepartmentDialogs } from "./dialogs.js";
import { DepartmentGroups } from "./DepartmentGroups.js";
import { TeamMap } from "./TeamMap.js";
import { act, api, current, departmentOf, openDialog, openTeamMap, reload, useDepartments } from "./store.js";

export { openTeamMap } from "./store.js";
import { useCrewFeatureEvent } from "../../view.js";
import { DEPARTMENTS_FEATURE } from "../../../../crew-departments.js";
import { t } from "../../locales/use-locale.js";

/** The map and the open dialog, over the whole window. */
function DepartmentsOverlay({ view }: { view: CrewView }) {
  const { list, dialog, map } = useDepartments();
  const [live, setLive] = useState("");
  const announce = useCallback((text: string) => setLive(text), []);
  useCrewFeatureEvent(DEPARTMENTS_FEATURE, "paused", (payload) => {
    const bot = view.roster.bots.find((entry) => entry.id === (payload as { botId?: string })?.botId);
    view.report(t("teams.dept.botPaused", { name: bot?.name ?? t("teams.dept.thisBot") }));
  });
  return <>
    {map && <TeamMap view={view} list={list} announce={announce} live={live} />}
    <DepartmentDialogs view={view} list={list} dialog={dialog} announce={announce} />
  </>;
}

botGroups.register({
  id: "departments",
  useClaimed: () => new Set(useDepartments().list.flatMap((department) => department.botIds)),
  render: (view, row) => <DepartmentGroups key="departments" view={view} row={row} />,
});
newItems.register({ id: "department", order: 30, label: () => t("ui.newDepartment"), run: () => openDialog({ kind: "create" }) });
paletteCommands.register({ id: "team-map", order: 40, label: () => t("teams.dept.map"), run: () => openTeamMap() });
// The map on the Workspace page too, once departments are in use (discovery/gates.ts).
workspaceEntries.register({ id: "team-map", order: 75, label: () => t("teams.dept.map"), description: () => t("ui.wsTeamMap"), icon: <Network size={16} />, open: () => openTeamMap() });
overlays.register({ id: "departments", render: (view) => <DepartmentsOverlay key="departments" view={view} /> });
chatMenuItems.register({ id: "department-move", get label() { return t("teams.dept.moveTo"); }, run: (record) => openDialog({ kind: "move-bot", botId: record.id }) });
// Shown once there is a department the bot is not in.
chatMenuItems.register({ id: "department-also-leads", appliesTo: ["bot"], get label() { return t("chatActions.alsoLeads"); },
  hidden: (record) => !current().list.some((department) => !department.botIds.includes(record.id)),
  run: (record) => openDialog({ kind: "also-leads", botId: record.id }) });
chatMenuItems.register({
  id: "department-chief", get label() { return t("teams.dept.makeChief"); },
  hidden: (record) => { const department = departmentOf(current().list, record.id); return !department || department.chiefId === record.id; },
  run: (record, view) => {
    const department = departmentOf(current().list, record.id);
    if (department) void act(async () => { await api.setChief(department.id, record.id); await reload(); }, view.report);
  },
});
chatMenuItems.register({
  id: "department-unchief", get label() { return t("teams.dept.removeChief"); },
  hidden: (record) => departmentOf(current().list, record.id)?.chiefId !== record.id,
  run: (record, view) => {
    const department = departmentOf(current().list, record.id);
    if (department) void act(async () => { await api.setChief(department.id, null); await reload(); }, view.report);
  },
});
