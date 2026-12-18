import { useCallback, useState } from "react";
import { chatMenuItems } from "../../slots/chat-menu.js";
import { overlays } from "../../slots/overlays.js";
import { sidebarSections } from "../../slots/sidebar.js";
import type { CrewView } from "../../slots/types.js";
import { DepartmentDialogs } from "./dialogs.js";
import { DepartmentsSection } from "./DepartmentsSection.js";
import { TeamMap } from "./TeamMap.js";
import { act, api, current, departmentOf, openDialog, reload, useDepartments } from "./store.js";
import { useCrewFeatureEvent } from "../../view.js";
import { DEPARTMENTS_FEATURE } from "../../../../crew-departments.js";

/** The map and the open dialog, over the whole window. */
function DepartmentsOverlay({ view }: { view: CrewView }) {
  const { list, dialog, map } = useDepartments();
  const [live, setLive] = useState("");
  const announce = useCallback((text: string) => setLive(text), []);
  useCrewFeatureEvent(DEPARTMENTS_FEATURE, "paused", (payload) => {
    const bot = view.roster.bots.find((entry) => entry.id === (payload as { botId?: string })?.botId);
    view.report(`${bot?.name ?? "This bot"} is paused with its department. Resume the department to send it work.`);
  });
  return <>
    {map && <TeamMap view={view} list={list} announce={announce} live={live} />}
    <DepartmentDialogs view={view} list={list} dialog={dialog} announce={announce} />
  </>;
}

sidebarSections.register({ id: "departments", order: 20, render: (view) => <DepartmentsSection key="departments" view={view} /> });
overlays.register({ id: "departments", render: (view) => <DepartmentsOverlay key="departments" view={view} /> });
chatMenuItems.register({ id: "department-move", label: "Move to department…", run: (record) => openDialog({ kind: "move-bot", botId: record.id }) });
chatMenuItems.register({
  id: "department-chief", label: "Make department chief",
  hidden: (record) => { const department = departmentOf(current().list, record.id); return !department || department.chiefId === record.id; },
  run: (record, view) => {
    const department = departmentOf(current().list, record.id);
    if (department) void act(async () => { await api.setChief(department.id, record.id); await reload(); }, view.report);
  },
});
chatMenuItems.register({
  id: "department-unchief", label: "Remove as department chief",
  hidden: (record) => departmentOf(current().list, record.id)?.chiefId !== record.id,
  run: (record, view) => {
    const department = departmentOf(current().list, record.id);
    if (department) void act(async () => { await api.setChief(department.id, null); await reload(); }, view.report);
  },
});
