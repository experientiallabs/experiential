import type { CrewFeature } from "./types.js";
import { share } from "./share.js";
import { connect } from "./connect.js";
import { botapi } from "./botapi.js";
import { tools } from "./tools.js";
import { assignments } from "./assignments.js";
import { plugins } from "./plugins.js";
import { backup } from "./backup.js";
import { localapps } from "./localapps.js";

/**
 * Every Crew feature's host module, in the order their tools, instructions and hooks apply.
 * Adding a feature is one line here (and one in `renderer/crew/features/index.ts`).
 * See `renderer/crew/EXTENDING.md`.
 */
export const crewFeatures: readonly CrewFeature[] = [
  share,
  connect,
  botapi,
  tools,
  assignments,
  plugins,
  backup,
  localapps,
];
