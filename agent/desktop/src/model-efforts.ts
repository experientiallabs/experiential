import type { CrewEffort } from "./crew-types.js";
import type { DesktopModel } from "./shared.js";

/** The efforts a bot or a message may ask for, in the order the gateway names them. */
export const EFFORT_ORDER: readonly CrewEffort[] = ["none", "minimal", "low", "medium", "high", "xhigh", "max", "persistent"];
/** What a model whose listing says nothing about efforts is offered (the older three). */
const UNSTATED: readonly CrewEffort[] = ["low", "medium", "high"];

/**
 * The efforts a model takes, from its catalog listing: the advertised ones in order, none for a model
 * that does not reason, and Low, Medium and High when the listing does not say.
 */
export function effortsFor(model: Pick<DesktopModel, "reasoning" | "reasoningEfforts"> | undefined): CrewEffort[] {
  if (model?.reasoning === false) return [];
  if (!model?.reasoningEfforts) return [...UNSTATED];
  return EFFORT_ORDER.filter((effort) => model.reasoningEfforts!.includes(effort));
}

/** The effort a run sends: the chosen one when the model takes it, else none (the model's own choice, Auto). */
export function supportedEffort(model: Pick<DesktopModel, "reasoning" | "reasoningEfforts"> | undefined, effort: string | null | undefined): CrewEffort | null {
  if (!effort) return null;
  return effortsFor(model).find((entry) => entry === effort) ?? null;
}
