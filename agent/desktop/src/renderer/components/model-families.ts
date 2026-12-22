import { useSyncExternalStore } from "react";
import type { DesktopModel } from "../../shared.js";

/**
 * Model families the person hid from the model pickers (Crew: Settings, Models). A family is the
 * served model's leading name ("gpt", "claude", "qwen"). The model a field already uses always stays
 * listed, so hiding a family never hides a choice that was made. Empty (nothing hidden) by default,
 * so the classic app's pickers are unchanged.
 */
let hidden: ReadonlySet<string> = new Set();
const listeners = new Set<() => void>();

/** The family of a catalog entry: an alias belongs to the model it serves. */
export function modelFamily(model: Pick<DesktopModel, "id" | "resolvesTo">): string {
  const served = (model.resolvesTo?.id ?? model.id).toLowerCase();
  const name = served.slice(served.lastIndexOf("/") + 1);
  return /^[a-z]+/.exec(name)?.[0] ?? name;
}

const NAMES: Record<string, string> = { gpt: "GPT", glm: "GLM", deepseek: "DeepSeek", minimax: "MiniMax", llama: "Llama", qwen: "Qwen", claude: "Claude", gemini: "Gemini", grok: "Grok", kimi: "Kimi", mistral: "Mistral", experiential: "Experiential" };
/** How a family reads in settings. */
export function familyName(family: string): string { return NAMES[family] ?? family.charAt(0).toUpperCase() + family.slice(1); }

/** Every family in a catalog, sorted by its name. */
export function modelFamilies(models: readonly DesktopModel[]): string[] {
  return [...new Set(models.map(modelFamily))].sort((a, b) => familyName(a).localeCompare(familyName(b)));
}

export function setHiddenFamilies(families: readonly string[]): void {
  hidden = new Set(families);
  for (const listener of listeners) listener();
}
const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; };
export function useHiddenFamilies(): ReadonlySet<string> { return useSyncExternalStore(subscribe, () => hidden, () => hidden); }

/** The models a picker lists: every family not hidden, and the model in use whatever its family. */
export function visibleModels(models: readonly DesktopModel[], value: string, families: ReadonlySet<string>): DesktopModel[] {
  return families.size === 0 ? [...models] : models.filter((model) => model.id === value || !families.has(modelFamily(model)));
}
