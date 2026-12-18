/**
 * Every Crew feature's renderer module. Each import registers the feature's slot entries
 * (`slots/*.ts`). Adding a feature is one line here (and one in `main/crew-features/index.ts`).
 * See `../EXTENDING.md`.
 */
import "./shell/index.js";
import "./updates/index.js";
import "./insights/index.js";
import "./inbox/index.js";
import "./appearance/index.js";
import "./rooms/index.js";
import "./departments/index.js";
import "./automations.js";
import "./workflows.js";

export {};
