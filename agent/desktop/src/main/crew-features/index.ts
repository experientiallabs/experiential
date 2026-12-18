import type { CrewFeature } from "./types.js";
import { botBrowser } from "./bot-browser.js";
import { computer } from "./computer.js";
import { sandboxDesktop } from "./sandbox-desktop.js";

/**
 * Every Crew feature's host module, in the order their tools, instructions and hooks apply.
 * Adding a feature is one line here (and one in `renderer/crew/features/index.ts`).
 * See `renderer/crew/EXTENDING.md`.
 */
export const crewFeatures: readonly CrewFeature[] = [
  computer,
  botBrowser,
  sandboxDesktop,
];
