import type { DesktopModel } from "../../shared.js";

/** The name a person recognizes: an alias shows the model it serves now, never only its internal name. */
export function modelLabel(model: DesktopModel): string {
  if (model.resolvesTo) return model.resolvesTo.name ?? model.resolvesTo.id;
  return model.name ?? model.id;
}

/** The platform's default aliases, shown as a muted role note on the model they serve. */
export const DEFAULT_ROLES = { "experiential-small": "small", "experiential-medium": "medium", "experiential-large": "large" } as const;
export type DefaultRole = (typeof DEFAULT_ROLES)[keyof typeof DEFAULT_ROLES];

/** One picker row: one real model, with the aliases that serve it folded in (never a row of their own). */
export type PickerRow = DesktopModel & { aliases: string[]; roles: DefaultRole[] };

/** The model an entry serves: the alias's target, or the entry itself. */
function servedId(model: DesktopModel): string { return model.resolvesTo?.id ?? model.id; }

/**
 * One row per served model. The row keeps the concrete model's id (so a pick pins the real model),
 * unless the value in use is one of its aliases: then that alias stays the row's id so the pick a
 * person made still reads as chosen. Prices and context come from whichever entry carries them.
 */
export function distinctModels(models: readonly DesktopModel[], value: string): PickerRow[] {
  const byServed = new Map<string, DesktopModel[]>();
  for (const model of models) {
    const key = servedId(model);
    byServed.set(key, [...byServed.get(key) ?? [], model]);
  }
  return [...byServed.entries()].map(([served, entries]) => {
    const chosen = entries.find((entry) => entry.id === value) ?? entries.find((entry) => entry.id === served) ?? entries[0]!;
    const aliases = entries.filter((entry) => entry.id !== served).map((entry) => entry.id);
    const roles = aliases.flatMap((id) => id in DEFAULT_ROLES ? [DEFAULT_ROLES[id as keyof typeof DEFAULT_ROLES]] : []);
    const priced = chosen.prices ? chosen : entries.find((entry) => entry.prices);
    const sized = chosen.contextWindow ? chosen : entries.find((entry) => entry.contextWindow);
    const promoted = chosen.promotion ? chosen : entries.find((entry) => entry.promotion);
    return {
      ...chosen,
      ...(priced?.prices ? { prices: priced.prices, priceIsUpperBound: priced.priceIsUpperBound } : {}),
      ...(sized?.contextWindow ? { contextWindow: sized.contextWindow } : {}),
      ...(promoted?.promotion ? { promotion: promoted.promotion } : {}),
      aliases, roles,
    };
  });
}

export interface PickerGroup { label: "current" | "promotional" | "all"; rows: PickerRow[]; start: number }

/**
 * The picker's rows in order: the model in use first ("Current", shown only while it matches the
 * search and filter), then promotional models, then the rest. Each model appears once; an alias never
 * gets a row of its own, but searching its id still finds the model it serves.
 */
export function pickerGroups(models: readonly DesktopModel[], value: string, query: string, promotionalOnly: boolean): { groups: PickerGroup[]; ordered: PickerRow[] } {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const matches = distinctModels(models, value).filter((model) => {
    if (promotionalOnly && !model.promotion) return false;
    const text = `${model.id} ${modelLabel(model)} ${model.resolvesTo?.id ?? ""} ${model.aliases.join(" ")} ${model.promotion ? "promotional " + model.promotion : ""}`.toLowerCase();
    return words.every((word) => text.includes(word));
  });
  const current = matches.filter((model) => model.id === value);
  const rest = matches.filter((model) => model.id !== value);
  const promoted = rest.filter((model) => model.promotion);
  const other = rest.filter((model) => !model.promotion);
  const groups: PickerGroup[] = [
    { label: "current", rows: current, start: 0 },
    { label: "promotional", rows: promoted, start: current.length },
    { label: "all", rows: other, start: current.length + promoted.length },
  ];
  return { groups, ordered: [...current, ...promoted, ...other] };
}
