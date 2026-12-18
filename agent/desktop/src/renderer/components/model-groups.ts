import type { DesktopModel } from "../../shared.js";

/** The name a person recognizes: an alias shows the model it serves now, never only its internal name. */
export function modelLabel(model: DesktopModel): string {
  if (model.resolvesTo) return model.resolvesTo.name ?? model.resolvesTo.id;
  return model.name ?? model.id;
}

export interface PickerGroup { label: "Current" | "Promotional" | "Models"; rows: DesktopModel[]; start: number }

/**
 * The picker's rows in order: the model in use first ("Current", shown only while it matches the
 * search and filter), then promotional models, then the rest. The current model is never repeated
 * further down.
 */
export function pickerGroups(models: readonly DesktopModel[], value: string, query: string, promotionalOnly: boolean): { groups: PickerGroup[]; ordered: DesktopModel[] } {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const matches = models.filter((model) => {
    if (promotionalOnly && !model.promotion) return false;
    const text = `${model.id} ${modelLabel(model)} ${model.resolvesTo?.id ?? ""} ${model.promotion ? "promotional " + model.promotion : ""}`.toLowerCase();
    return words.every((word) => text.includes(word));
  });
  const current = matches.filter((model) => model.id === value);
  const rest = matches.filter((model) => model.id !== value);
  const promoted = rest.filter((model) => model.promotion);
  const other = rest.filter((model) => !model.promotion);
  const groups: PickerGroup[] = [
    { label: "Current", rows: current, start: 0 },
    { label: "Promotional", rows: promoted, start: current.length },
    { label: "Models", rows: other, start: current.length + promoted.length },
  ];
  return { groups, ordered: [...current, ...promoted, ...other] };
}
