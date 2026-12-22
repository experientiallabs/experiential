import type { LocaleCode } from "../index.js";
import type { SetupPack } from "./setup.js";
import { setupPacks1 } from "./setup-packs-1.js";
import { setupPacks2 } from "./setup-packs-2.js";

/** The setup import and export text in each translated language; every pack spreads its own. */
export const setupPacks: Record<Exclude<LocaleCode, "en">, SetupPack> = { ...setupPacks1, ...setupPacks2 };
