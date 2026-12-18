import { useSyncExternalStore } from "react";
import type { Turn } from "../../../../shared.js";
import { promptOf } from "../message-model.js";
import { stepDetail, stepLabel, type Step } from "./steps.js";
import { t } from "../../locales/use-locale.js";

/** The Activity panel's filters; `label` is a locale key. */
export type ActivityFilter = "all" | "commands" | "files" | "web" | "teammates" | "failed";
export const ACTIVITY_FILTERS: { id: ActivityFilter; label: string }[] = [
  { id: "all", label: "chatui.activity.filter.all" }, { id: "commands", label: "chatui.activity.filter.commands" }, { id: "files", label: "chatui.activity.filter.files" },
  { id: "web", label: "chatui.activity.filter.web" }, { id: "teammates", label: "chatui.activity.filter.teammates" }, { id: "failed", label: "chatui.activity.filter.failed" },
];
const KIND: Record<string, Exclude<ActivityFilter, "all" | "failed">> = {
  bash: "commands", read: "files", write: "files", edit: "files", grep: "files", find: "files", ls: "files",
  web_search: "web", web_fetch: "web", host_browser: "web", subagent: "teammates",
};

/** Which filter a tool belongs to, besides All and Failed (null: only All). */
export function stepKind(tool: string): Exclude<ActivityFilter, "all" | "failed"> | null {
  return KIND[tool] ?? null;
}

export function matches(step: Step, filter: ActivityFilter): boolean {
  switch (filter) {
    case "all": return true;
    case "failed": return step.status === "failed";
    default: return stepKind(step.tool) === filter;
  }
}

/** Every tool step of a turn, teammates and plan updates included, in the order they started. */
export function allSteps(turn: Turn): Step[] {
  const running = !turn.events.some((event) => event.type === "run_end");
  const steps = new Map<string, Step>();
  for (const event of turn.events) {
    if (event.type === "tool_start") steps.set(event.id, { id: event.id, tool: event.name, args: event.args, output: "", status: "running",
      label: event.name === "subagent" ? t("chatui.step.subagent.past") : stepLabel(event.name, event.args), detail: stepDetail(event.name, event.args), startedAt: event.ts, durationMs: null });
    else if (event.type === "tool_update") { const step = steps.get(event.id); if (step) step.output = event.output; }
    else if (event.type === "tool_end") {
      const step = steps.get(event.id);
      if (step) Object.assign(step, { output: event.output, status: event.isError ? "failed" : "completed", durationMs: event.durationMs });
    }
  }
  const list = [...steps.values()];
  if (!running) for (const step of list) if (step.status === "running") step.status = "no_result";
  return list;
}

export interface ActivityGroup { turnId: string; title: string; at: number | null; running: boolean; steps: Step[] }

/** The conversation's turns newest first, each with its matching steps newest first; turns with none left out. */
export function activityGroups(turns: readonly Turn[], filter: ActivityFilter): ActivityGroup[] {
  const groups: ActivityGroup[] = [];
  for (const turn of [...turns].sort((a, b) => b.index - a.index)) {
    const steps = allSteps(turn).filter((step) => matches(step, filter)).reverse();
    if (steps.length === 0) continue;
    const prompt = promptOf(turn);
    const title = prompt.text.replace(/\s+/g, " ").trim();
    groups.push({ turnId: turn.id, title: title.length > 80 ? `${title.slice(0, 79)}…` : title || t("chatui.message.yours"), at: prompt.ts,
      running: !turn.events.some((event) => event.type === "run_end"), steps });
  }
  return groups;
}

/** Step counts per filter, for the filter row. */
export function filterCounts(turns: readonly Turn[]): Record<ActivityFilter, number> {
  const counts: Record<ActivityFilter, number> = { all: 0, commands: 0, files: 0, web: 0, teammates: 0, failed: 0 };
  for (const turn of turns) for (const step of allSteps(turn)) for (const { id } of ACTIVITY_FILTERS) if (matches(step, id)) counts[id] += 1;
  return counts;
}

// The Activity panel beside the chat. One per window; the builder's menu entry opens it.
let open: string | null = null;
const listeners = new Set<() => void>();
const notify = () => { for (const listener of listeners) listener(); };

/** Opens the Activity panel for a conversation. */
export function openActivityPanel(conversationId: string): void { open = conversationId; notify(); }
export function closeActivityPanel(): void { open = null; notify(); }
/** Whether the Activity panel is open beside `conversationId`. */
export function useActivityPanelOpen(conversationId: string | null): boolean {
  const target = useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => open, () => null);
  return target !== null && target === conversationId;
}
