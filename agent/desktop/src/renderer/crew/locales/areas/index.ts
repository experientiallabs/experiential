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
import { p6MediaEn } from "./p6-media.js";
import { knowledgePanesEn } from "./knowledge-panes.js";
/** Every area's English text. Merged into `en`; each translated pack has its own copy of these keys. */
import { knowledgeEn } from "./knowledge.js";
import { browserEn } from "./browser.js";
import { voiceEn } from "./voice.js";
export const areasEn = { ...updatesEn, ...insightsEn, ...secretsEn, ...inboxEn, ...appearanceEn, ...moreEn, ...roomsHeadEn, ...autoChatEn, ...chatSlotsEn, ...queueEn, ...dedupeEn, ...p6MediaEn, ...knowledgePanesEn, ...knowledgeEn, ...browserEn, ...voiceEn, ...automationsEn } as const;
