import type { PackLocale } from "../index.js";
import { uiModelsEn } from "./ui-models.js";
import { uiPacks1 } from "./ui-packs-1.js";
import { uiPacks2 } from "./ui-packs-2.js";

/** Words the shared ui layer shows by itself (dialogs, toasts, menus, approvals, the media viewer, credits). */
export const uiEn = {
  ...uiModelsEn,
  "ui.close": "Close",
  "ui.dismiss": "Dismiss",
  "ui.undo": "Undo",
  "ui.more": "More",
  "ui.details": "Details",
  "ui.decline": "Decline",
  "ui.allowOnce": "Allow once",
  "ui.allowForChat": "Allow for this chat",
  "ui.moreWays": "More ways to allow",
  "ui.previous": "Previous",
  "ui.next": "Next",
  "ui.download": "Download",
  "ui.allItems": "All items",
  "ui.zoomIn": "Zoom in",
  "ui.zoomOut": "Zoom out",
  "ui.position": "{index} of {count}",
  "ui.deleted": "Deleted {name}",
  "ui.workspace": "Workspace",
  "ui.newDepartment": "New department",
  "ui.newPlace": "New place",
  "ui.otherWays": "Other ways to start",
  "ui.starterNova": "Writes, runs and fixes code.",
  "ui.starterOrin": "Finds and checks facts.",
  "ui.starterWren": "Turns notes into clear documents.",
  "ui.wsBoard": "Cards your bots work on",
  "ui.wsProblems": "Runs that failed and need a look",
  "ui.wsAutomations": "Schedules and triggers",
  "ui.wsWorkflows": "Saved runs to repeat",
  "ui.wsFiles": "Team files and what changed",
  "ui.wsMeetings": "Recorded and imported meetings",
  "ui.wsSkills": "Skills your bots can use",
  "ui.wsTemplates": "Ready-made bots and crews",
  "ui.wsApps": "Connected apps and saved pages",
  "ui.wsPlugins": "Add-ons for your crew",
  "ui.backToWorkspace": "Back to Workspace",
  "ui.backToChat": "Back to chat",
  "ui.skillsAll": "All skills",
  "ui.skillsShow": "Show",
  "ui.appsEmpty": "No apps yet. Connect one, or save one a bot made in a chat.",
  "ui.wsActive": "Active: {count}",
  "ui.wsNotes": "Notes: {count}",
  "ui.previousMonth": "Previous month",
  "ui.nextMonth": "Next month",
  "ui.today": "Today",
  "ui.clear": "Clear",
  "ui.chooseDate": "Choose a date",
  "ui.chooseTime": "Choose a time",
  "ui.time": "Time",
  "ui.invalidTime": "Enter a time like 09:30",
  "ui.credits.one": "{amount} credit",
  "ui.credits.other": "{amount} credits",
} as const;

type UiKey = keyof typeof uiEn;
export type UiPack = Record<UiKey, string> & Partial<Record<`ui.credits.${"few" | "many"}`, string>>;

/** The ui words in each translated language (English above; the languages split across two files). */
export const uiPacks: Record<PackLocale, UiPack> = { ...uiPacks1, ...uiPacks2 };
