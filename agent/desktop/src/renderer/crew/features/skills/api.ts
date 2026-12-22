import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import type { SkillsApi } from "../../../../main/crew-features/skills.js";
import type { SkillItem } from "../../../../main/crew-features/skills-service.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { t } from "../../locales/use-locale.js";

export type { SkillItem };
export type { SkillProposal } from "../../../../main/crew-features/skills.js";
import type { SkillProposal } from "../../../../main/crew-features/skills.js";
import { skillWords } from "../../../../skill-title.js";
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
let finder: { open: boolean; location: string } = { open: false, location: "all" };
const watchers = new Set<() => void>();
export function openFinder(location = "all"): void { finder = { open: true, location }; watchers.forEach((watch) => watch()); }
export function closeFinder(): void { finder = { ...finder, open: false }; watchers.forEach((watch) => watch()); }
export function useFinderState() {
  return useSyncExternalStore((watch) => { watchers.add(watch); return () => watchers.delete(watch); }, () => finder);
}

const ORIGIN: Record<SkillItem["origin"], { label: string; hint: string }> = {
  own: { label: "knowledge.skills.origin.own", hint: "knowledge.skills.origin.ownHint" },
  learned: { label: "knowledge.skills.origin.learned", hint: "knowledge.skills.origin.learnedHint" },
  imported: { label: "knowledge.skills.origin.imported", hint: "knowledge.skills.origin.importedHint" },
  library: { label: "knowledge.skills.origin.library", hint: "knowledge.skills.origin.libraryHint" },
  builtin: { label: "knowledge.skills.origin.builtin", hint: "knowledge.skills.origin.builtinHint" },
  found: { label: "knowledge.skills.origin.found", hint: "knowledge.skills.origin.foundHint" },
  project: { label: "skills2.origin.project", hint: "skills2.origin.projectHint" },
};
export const originOf = (item: Pick<SkillItem, "origin">) => ({ label: t(ORIGIN[item.origin].label), hint: t(ORIGIN[item.origin].hint) });

/** The person-facing title of a skill name: "weekly-report" reads "Weekly report". */
export const titleOf = (name: string) => name.replace(/-/g, " ").replace(/^./, (letter) => letter.toUpperCase());

/** How a proposal reads in its card and review dialog. */
export function proposalWords(proposal: Pick<SkillProposal, "action" | "name" | "newName" | "replaces">): { kind: string; title: string; action: string } {
  // One name per skill (N7): proposals read the skill's words, never its command id.
  const name = skillWords(proposal.name), newName = proposal.newName ? skillWords(proposal.newName) : "";
  switch (proposal.action) {
    case "update": return { kind: t("knowledge.skills.words.change"), title: t("knowledge.skills.words.reviewChange", { name }), action: t("knowledge.skills.words.applyChange") };
    case "rename": return { kind: t("knowledge.skills.words.rename"), title: t("knowledge.skills.words.renameTitle", { name, newName }), action: t("knowledge.skills.words.rename") };
    case "delete": return { kind: t("knowledge.skills.words.delete"), title: t("knowledge.skills.words.deleteTitle", { name }), action: t("knowledge.skills.words.deleteSkill") };
    case "disable": return { kind: t("knowledge.skills.words.turnOff"), title: t("knowledge.skills.words.turnOffTitle", { name }), action: t("knowledge.skills.words.turnOff") };
    case "enable": return { kind: t("knowledge.skills.words.turnOn"), title: t("knowledge.skills.words.turnOnTitle", { name }), action: t("knowledge.skills.words.turnOn") };
    default: return { kind: t(proposal.replaces ? "knowledge.skills.words.change" : "knowledge.skills.words.new"), title: t("knowledge.skills.words.reviewNew", { name }), action: t("knowledge.skills.words.enableReviewed") };
  }
}

/** "Used 3 times, last Dec 17" for a skill's use count. */
export function usageLine(usage: { count: number; lastAt: number } | undefined): string {
  if (!usage?.count) return t("knowledge.skills.usage.never");
  const last = new Date(usage.lastAt).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  return usage.count === 1 ? t("knowledge.skills.usage.once", { date: last }) : t("knowledge.skills.usage.times", { count: usage.count, date: last });
}
