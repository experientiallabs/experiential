import { skills } from "./skills.js";
import { board } from "./board.js";
import type { CrewFeature } from "./types.js";
import { memory } from "./memory.js";

/**
 * Every Crew feature's host module, in the order their tools, instructions and hooks apply.
 * Adding a feature is one line here (and one in `renderer/crew/features/index.ts`).
 * See `renderer/crew/EXTENDING.md`.
 */
export const crewFeatures: readonly CrewFeature[] = [
  skills,
  board,
  memory,
];
