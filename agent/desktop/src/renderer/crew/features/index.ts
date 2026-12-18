/**
 * Every Crew feature's renderer module. Each import registers the feature's slot entries
 * (`slots/*.ts`). Adding a feature is one line here (and one in `main/crew-features/index.ts`).
 * See `../EXTENDING.md`.
 */
import "./share/index.js";
import "./connect/index.js";
import "./botapi/index.js";
import "./assignments/index.js";
import "./tools/index.js";
import "./plugins/index.js";
import "./backup/index.js";
import "./localapps/index.js";

export {};
