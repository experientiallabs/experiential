/** English text of computer use across the app (chat starters, page picks, hand-offs, routines, saved steps, the map); the other languages are in `computer-cross-packs-*.ts`. */
import type { LocaleCode } from "../index.js";

const computerCrossBaseEn = {
  "starters.label": "Ways to start",
  "starters.research.title": "Research something",
  "starters.research.line": "Look into a topic and bring back what matters",
  "starters.research.text": "Research ",
  "starters.computer.title": "Work on my computer",
  "starters.computer.line": "Use apps and pages on its computer",
  "starters.computer.text": "On my computer, ",
  "starters.catchUp.title": "Catch me up",
  "starters.catchUp.line": "Sum up what changed while you were away",
  "starters.catchUp.text": "Catch me up on ",
  "starters.automate.title": "Automate a task",
  "starters.automate.line": "Set up something it does on a schedule",
  "starters.automate.text": "Every weekday morning, ",
  "browser.pick.add": "Add to message",
  "browser.pick.area": "Area",
  "browser.pick.drawing": "Drawing",
  "browser.draw.box": "Box",
  "browser.draw.pen": "Pen",
  "browser.draw.undo": "Undo",
  "browser.draw.clear": "Clear",
  "browser.draw.attach": "Attach drawing",
  "browser.draw.tools": "Drawing tools",
  "browser.chrome.heldTabs": "Tabs {name} holds in your Chrome",
  "browser.tab.recordSteps": "Record browser steps",
  "browser.tab.recordStepsLine": "Keep a picture of each step in the chat.",
  "browser.pick.spot": "Spot",
  "browser.pick.title": "The part of the page you picked goes with your next message",
  "files.changedHere.title": "Changed in this chat",
  "files.changedHere.empty": "Files {name} makes or changes in this chat will show up here.",
  "workflows.computer.progress": "{done} of {total}",
  "workflows.computer.stopped": "Stopped at action {action}: {why}",
  "screen.watch": "Watch",
  "screen.watch.title": "Watch what the bot is doing on its screen",
  "screen.botScreen": "Bot's screen",
  "screen.botScreen.title": "Open {name}'s screen",
  "screen.botScreen.live": "Working now",
  "screen.point.title": "Point at the screen and ask",
  "screen.point.anywhere": "Point at the screen and ask. In any app, hold ⌃⌥ and point at anything.",
  "screen.handoff.label": "A bot needs you",
  "screen.handoff.needs": "{name} needs you: {instruction}",
  "screen.handoff.preview": "Watch the screen",
  "screen.handoff.minutes.one": "{count} minute left",
  "screen.handoff.minutes.other": "{count} minutes left",
  "screen.handoff.check": "This is a check for people. Solve it yourself; bots may not.",
  "screen.handoff.addNote": "Add a note",
  "screen.handoff.note": "Note for the bot",
  "screen.handoff.notePlaceholder": "Tell {name} anything it should know",
  "screen.handoff.skip": "Skip",
  "screen.handoff.takeOver": "Take over",
  "screen.handoff.done": "I'm done",
  "screen.routines.title": "Routines",
  "screen.routines.empty": "{name} has no scheduled tasks yet.",
  "screen.routines.create": "Create schedule",
  "screen.routines.open": "Open schedules",
  "screen.routines.needs": "Needs you",
  "screen.routines.paused": "Paused",
  "screen.routines.running": "Running",
  "screen.routines.queued": "Queued",
  "screen.routines.on": "Scheduled",
  "screen.routines.where.mac": "Runs on this Mac. A run never moves to another computer.",
  "screen.routines.where.sandbox": "Runs on {name}'s private desktop. A run never moves to another computer.",
  "screen.routines.where.pick": "Runs on the computer {name} picks in its chat.",
  "screen.routines.where.off": "Runs without a computer.",
  "screen.steps.namePlaceholder": "Name, such as Send the weekly report",
  "screen.steps.saved": "Saved these steps · next time no AI",
  "screen.steps.repeated": "Repeated saved steps · no AI",
  "screen.steps.forget": "Forget",
  "screen.steps.forgotten": "Forgotten",
  "screen.steps.forgetFailed": "Couldn't forget these steps. Try again.",
  "screen.steps.repeating": "Repeating saved steps...",
  "screen.steps.repeatFailed": "The saved steps stopped.",
  "screen.steps.setting": "Repeat computer tasks without AI",
  "screen.steps.settingMacOnly": "When you ask a bot for a computer task it has done before, it repeats the saved steps instead of asking the AI. Works on macOS only for now.",
  "screen.map.label": "{name}'s screen",
  "screen.map.empty": "No picture yet",
  "screen.map.working": "Working",
  "screen.map.idle": "Idle",
} as const;

/** One language's copy of these keys; Polish, Russian and Ukrainian add their extra plural forms. */
export type ComputerCrossPack = Record<keyof typeof computerCrossBaseEn, string> & Record<string, string>;
export type ComputerCrossLocale = Exclude<LocaleCode, "en">;

import { computerCrossPacks1 } from "./computer-cross-packs-1.js";
import { computerCrossPacks2 } from "./computer-cross-packs-2.js";

import { computerUiEn, type ComputerUiPack } from "./computer-ui.js";
import { computerUiPacks } from "./computer-ui-packs.js";

/** The English text, with the docked asks, menus and failure lines of `computer-ui.ts`. */
export const computerCrossEn = { ...computerCrossBaseEn, ...computerUiEn } as const;
const basePacks = { ...computerCrossPacks1, ...computerCrossPacks2 } as Record<ComputerCrossLocale, ComputerCrossPack>;
/** The same keys in every other language Crew ships. */
export const computerCrossPacks = Object.fromEntries((Object.keys(basePacks) as ComputerCrossLocale[]).map((code) => [code, { ...basePacks[code], ...computerUiPacks[code] }])) as unknown as Record<ComputerCrossLocale, ComputerCrossPack & ComputerUiPack>;
