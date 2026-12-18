import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import type { SkillsApi } from "../../../../main/crew-features/skills.js";
import type { SkillItem } from "../../../../main/crew-features/skills-service.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";

export type { SkillItem };
export type { SkillProposal } from "../../../../main/crew-features/skills.js";
import type { SkillProposal } from "../../../../main/crew-features/skills.js";
export type { FinderFolder, Snapshot } from "../../../../main/crew-features/skills-service.js";

export const skillsApi = crewFeature<SkillsApi>("skills");

/** Errors from the host arrive wrapped by Electron's invoke; show only the message. */
export const problemText = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** Loads with `load` and reloads whenever a skill changes anywhere. */
export function useSkillsData<T>(load: () => Promise<T>, deps: readonly unknown[]): { data: T | null; problem: string | null; reload: () => void } {
  const [data, setData] = useState<T | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const reload = useCallback(() => setTick((value) => value + 1), []);
  useEffect(() => {
    let current = true;
    load().then((value) => { if (current) { setData(value); setProblem(null); } }, (error) => { if (current) setProblem(problemText(error)); });
    return () => { current = false; };
  }, [...deps, tick]);
  useCrewFeatureEvent("skills", "changed", reload);
  return { data, problem, reload };
}

/** The Skill Finder is a page over the chat; it opens from the sidebar or from a bot's Skills tab. */
let finder: { open: boolean; location: string } = { open: false, location: "library" };
const watchers = new Set<() => void>();
export function openFinder(location = "library"): void { finder = { open: true, location }; watchers.forEach((watch) => watch()); }
export function closeFinder(): void { finder = { ...finder, open: false }; watchers.forEach((watch) => watch()); }
export function useFinderState() {
  return useSyncExternalStore((watch) => { watchers.add(watch); return () => watchers.delete(watch); }, () => finder);
}

const ORIGIN: Record<SkillItem["origin"], { label: string; hint: string }> = {
  own: { label: "Own", hint: "Only this bot has it." },
  learned: { label: "Learned", hint: "The bot proposed it and you enabled it." },
  imported: { label: "Imported", hint: "Brought in from this computer." },
  library: { label: "Library", hint: "In the shared library: every bot has it unless you turn it off here." },
  builtin: { label: "Built-in", hint: "Comes with the app. Read-only; run it from the skill tiles." },
  found: { label: "This computer", hint: "Found in another tool's skills folder. Read-only until you copy it into the library." },
};
export const originOf = (item: Pick<SkillItem, "origin">) => ORIGIN[item.origin];

/** The person-facing title of a skill name: "weekly-report" reads "Weekly report". */
export const titleOf = (name: string) => name.replace(/-/g, " ").replace(/^./, (letter) => letter.toUpperCase());

/** How a proposal reads in its card and review dialog. */
export function proposalWords(proposal: Pick<SkillProposal, "action" | "name" | "newName" | "replaces">): { kind: string; title: string; action: string } {
  switch (proposal.action) {
    case "update": return { kind: "Skill change", title: `Review the change to ${proposal.name}`, action: "Apply change" };
    case "rename": return { kind: "Rename", title: `Rename ${proposal.name} to ${proposal.newName}?`, action: "Rename" };
    case "delete": return { kind: "Delete", title: `Delete ${proposal.name}?`, action: "Delete skill" };
    case "disable": return { kind: "Turn off", title: `Turn off ${proposal.name}?`, action: "Turn off" };
    case "enable": return { kind: "Turn on", title: `Turn on ${proposal.name}?`, action: "Turn on" };
    default: return { kind: proposal.replaces ? "Skill change" : "New skill", title: `Review ${proposal.name} before enabling`, action: "Enable reviewed skill" };
  }
}

/** "Used 3 times, last Dec 17" for a skill's use count. */
export function usageLine(usage: { count: number; lastAt: number } | undefined): string {
  if (!usage?.count) return "Not used yet";
  const last = new Date(usage.lastAt).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  return usage.count === 1 ? `Used once, last ${last}` : `Used ${usage.count} times, last ${last}`;
}
