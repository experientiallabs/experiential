import type { HelpApi } from "../../../../main/crew-features/help.js";
import { crewFeature } from "../../view.js";

/** Help's outside pages (docs, feedback, release notes, license), opened by kind in the person's browser. */
export const help = crewFeature<HelpApi>("help");
