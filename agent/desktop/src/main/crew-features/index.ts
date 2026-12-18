import { skills } from "./skills.js";
import { board } from "./board.js";
import { memory } from "./memory.js";
import { meetings } from "./meetings.js";
import { files } from "./files.js";
import { data } from "./data.js";
import type { CrewFeature } from "./types.js";

/**
 * Every Crew feature's host module, in the order their tools, instructions and hooks apply.
 * Adding a feature is one line here (and one in `renderer/crew/features/index.ts`).
 * See `renderer/crew/EXTENDING.md`.
 */
export const crewFeatures: readonly CrewFeature[] = [
  skills,
  board,
  memory,
  meetings,
  files,
  data,
];
