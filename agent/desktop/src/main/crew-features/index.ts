import { shellFeature } from "./shell/index.js";
import type { CrewFeature } from "./types.js";

/**
 * Every Crew feature's host module, in the order their tools, instructions and hooks apply.
 * Adding a feature is one line here (and one in `renderer/crew/features/index.ts`).
 * See `renderer/crew/EXTENDING.md`.
 */
export const crewFeatures: readonly CrewFeature[] = [
  shellFeature,
];
