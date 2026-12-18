import { CalendarClock, Workflow } from "lucide-react";
import { t, useT } from "../../locales/use-locale.js";
import { slashCommands } from "../../slots/slash.js";
import type { SlashCommandItem } from "../../slots/types.js";
import { useWorkflows } from "../../workflows/store.js";
import { openKnowledgeDialog } from "./dialogs.js";

/** "topic, audience" for a workflow's inputs, as the menu row's hint. */
export function inputsHint(inputs: readonly { name: string }[]): string | undefined {
  return inputs.length ? t("knowledge.slash.inputs", { inputs: inputs.map((input) => input.name).join(", ") }) : undefined;
}

// Saved workflows: "/name" runs one. The host reads the message (main/crew/workflows/slash.ts), so
// picking a row only writes "/name " for its inputs; the menu shows them as the row's hint.
slashCommands.register({ id: "workflows", order: 40, use: () => {
  useT();
  const { list } = useWorkflows();
  return (list ?? []).map((workflow): SlashCommandItem => ({ name: workflow.name, description: workflow.summary || t("knowledge.slash.workflow"),
    hint: inputsHint(workflow.inputs), tag: t("knowledge.slash.workflowTag"), icon: <Workflow size={15} />, takesText: true }));
} });

// Rooms only: "/schedule" sends this message to the room later, as a one-off schedule.
slashCommands.register({ id: "schedule", order: 30, use: ({ chat }) => {
  useT();
  if (chat.kind !== "channel") return [];
  return [{ name: "schedule", description: t("knowledge.slash.schedule"), icon: <CalendarClock size={15} />, takesText: true,
    refusesAttachments: t("knowledge.slash.scheduleAttachments"),
    run: (text) => openKnowledgeDialog({ kind: "schedule", chat, text }) }];
} });
