/** English text of the computer, screen and browser surfaces' docked asks, menus and plain failure lines; the other languages are in `computer-ui-packs.ts`. */
import type { LocaleCode } from "../index.js";

export const computerUiEn = {
  "computer.dock.needsYou": "{name} needs you",
  "computer.tab.worksOn": "Works on",
  "computer.screen.liveFailed": "Couldn't show the screen.",
  "computer.permission.failed": "Couldn't open System Settings.",
  "computer.permission.retry": "Retry",
  "computer.permission.notNow": "Not now",
  "computer.permission.detail": "Driver detail",
  "computer.permission.driver": "Driver: {driver}",
  "computer.permission.setUp": "Set up access",
  "computer.point.add": "Add to message",
  "computer.point.spot": "Spot",
  "computer.point.area": "Area",
  "computer.point.screen": "Screen",
  "computer.point.remove": "Remove {name}",
  "computer.point.chips": "Screen pictures for the next message",
  "computer.desktop.keepRunning": "Keep {name}'s desktop running",
  "computer.desktop.keepRunningLine": "It does not stop after sitting unused.",
  "computer.desktop.settingUp": "Setting up {name}'s desktop",
  "computer.fix.chooseModel": "Choose a model",
  "computer.fix.useSandbox": "Use Private sandbox",
  "computer.phase.capturing": "Capturing this computer's screen...",
  "computer.desktop.preparingStep": "Preparing the desktop · step {step} of {of}",
  "computer.desktop.preparingNow": "Preparing the desktop...",
  "computer.desktop.failed": "Couldn't check the private desktop.",
  "computer.desktop.more": "More for {name}'s desktop",
  "computer.desktops.setupHint": "Set it up from a bot's Screen tab.",
  "computer.copy": "Copy",
  "computer.copied": "Copied",
  "computer.copyDetails": "Copy details",
  "computer.browser.extensionsFailed": "Couldn't list the extensions.",
  "computer.browser.popOut": "Pop out",
  "computer.browser.fullScreen": "Full screen",
  "computer.browser.view": "View",
  "computer.browser.more": "More",
  "computer.browser.userKept": "You have control. It goes back to {name} after 5 minutes without input.",
  "computer.browser.userBrief": "You have control. It goes back after a few seconds without input.",
  "computer.browser.liveFailed": "Couldn't show the page.",
  "computer.browser.moreRequests": "Requests waiting: {count}",
} as const;

/** One language's copy of these keys. */
export type ComputerUiPack = Record<keyof typeof computerUiEn, string>;
export type ComputerUiLocale = Exclude<LocaleCode, "en">;
