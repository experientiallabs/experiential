import { appearanceEn } from "./appearance.js";
import { chatSlotsEn } from "./chat-slots.js";
import { inboxEn } from "./inbox.js";
import { insightsEn } from "./insights.js";
import { moreEn } from "./more.js";
import { secretsEn } from "./secrets.js";
import { updatesEn } from "./updates.js";

/** Every area's English text. Merged into `en`; each translated pack has its own copy of these keys. */
export const areasEn = { ...updatesEn, ...insightsEn, ...secretsEn, ...inboxEn, ...appearanceEn, ...moreEn, ...chatSlotsEn } as const;
