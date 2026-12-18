import { appearanceEn } from "./appearance.js";
import { autoChatEn } from "./auto-chat.js";
import { automationsEn } from "./automations.js";
import { chatSlotsEn } from "./chat-slots.js";
import { dedupeEn } from "./dedupe.js";
import { inboxEn } from "./inbox.js";
import { insightsEn } from "./insights.js";
import { moreEn } from "./more.js";
import { secretsEn } from "./secrets.js";
import { roomsHeadEn } from "./rooms-head.js";
import { updatesEn } from "./updates.js";
import { queueEn } from "./queue.js";

/** Every area's English text. Merged into `en`; each translated pack has its own copy of these keys. */
export const areasEn = { ...updatesEn, ...insightsEn, ...secretsEn, ...inboxEn, ...appearanceEn, ...moreEn, ...roomsHeadEn, ...autoChatEn, ...chatSlotsEn, ...queueEn, ...dedupeEn, ...automationsEn } as const;
