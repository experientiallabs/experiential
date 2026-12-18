/**
 * Every Crew feature's renderer module. Each import registers the feature's slot entries
 * (`slots/*.ts`). Adding a feature is one line here (and one in `main/crew-features/index.ts`).
 * See `../EXTENDING.md`.
 */
import "./skills/index.js";
import "./board/index.js";
import "./memory/index.js";
import "./meetings/index.js";
import "./files/index.js";
import "./data/index.js";
