import type { PendingPoint } from "./points.js";
import type { CrewChat } from "../../../shared.js";
import type { LocalApp } from "../../local-apps.js";
import type { HelperState } from "../native/helper.js";
import type { Pin } from "./places.js";
import type { SavedSteps } from "./steps.js";
import type { ActivityEntry, ComputerControlState } from "./control.js";
import type { FrameRecord } from "./frames.js";
import type { SandboxStatus } from "./sandbox.js";
import type { ComputerPermissions, ComputerPlace, DisplayInfo } from "./types.js";

export type { ActivityEntry, ComputerControlState, ComputerPermissions, ComputerPlace, DisplayInfo, FrameRecord, SandboxStatus };

/** A bot's computer setting, saved as `extensions.computer` on the bot. */
export interface ComputerExtension {
  place: ComputerPlace;
  /** The display the bot looks at first (its id); the main one when absent. */
  display?: string;
  /** False: the bot may not run shell commands (bash) on this computer. */
  shell?: boolean;
}

/** Settings that apply to every bot. Computer use starts off: the user turns it on. */
export interface ComputerSettings {
  enabled: boolean; keepAwake: boolean;
  /** Hold ⌃⌥ in any app to point at the screen and ask the open bot. */
  pointAnywhere: boolean;
  /** Triple-tap ⌃ in any app to record what you do for the open bot. */
  showAndTell: boolean;
  /** Save a turn's computer steps and run them again without the model. */
  savedSteps: boolean;
  /** Record the microphone with show and tell, transcribed through the gateway. */
  narration: boolean;
}

export interface ComputerOverview {
  settings: ComputerSettings;
  permissions: ComputerPermissions;
  control: ComputerControlState;
  /** The global stop shortcut, as Electron writes it, and whether it is registered. */
  shortcut: { accelerator: string; registered: boolean };
  /** "stub" in tests: the screen is simulated. */
  driver: "mac" | "stub";
  displays: DisplayInfo[];
  platform: "darwin" | "linux" | "other";
}

export interface PreviewFrame { dataUrl: string; width: number; height: number; at: number }
/** A part of a frame the user pointed at, in that frame's pixels. A spot is a region with no size. */
export interface PointRegion { x: number; y: number; width: number; height: number }

/** The renderer-facing actions of the computer feature (`crewFeature<ComputerApi>("computer")`). */
export interface ComputerApi {
  overview(): Promise<ComputerOverview>;
  setSettings(change: Partial<ComputerSettings>): Promise<ComputerOverview>;
  requestAccess(kind: "screen" | "accessibility"): Promise<ComputerOverview>;
  relaunch(): Promise<void>;
  setPlace(botId: string, place: ComputerPlace): Promise<void>;
  setDisplay(botId: string, displayId: string | null): Promise<void>;
  /** Whether the bot may run shell commands on this computer. */
  setShell(botId: string, allowed: boolean): Promise<void>;
  /** Every bot's computer, its state and its latest picture, for Settings. */
  computers(): Promise<{ botId: string; name: string; place: ComputerPlace; working: boolean; frame: FrameRecord | null }[]>;
  /** Servers this bot's shell started that still listen on this computer. */
  localApps(botId: string): Promise<LocalApp[]>;
  stopLocalApp(botId: string, group: number): Promise<LocalApp[]>;
  openLocalApp(url: string): Promise<void>;
  /** Show and tell from the app: start or stop recording for the chat open now. */
  startRecording(): Promise<void>;
  /** Stops; `request` says what the bot should do with the recording. */
  stopRecording(request?: string): Promise<void>;
  recording(): Promise<boolean>;
  recordings(conversationId: string): Promise<{ name: string; path: string }[]>;
  openRecording(conversationId: string, name: string): Promise<void>;
  /** Opens the computer settings file in the default editor. */
  openSettingsFile(): Promise<void>;
  /** This chat's pin: where it works regardless of the bot's setting (null: follow the bot). */
  pin(conversationId: string): Promise<Pin | null>;
  setPin(conversationId: string, place: Pin["place"] | null): Promise<void>;
  /** Whether this chat lets a model without picture input use the screen anyway. */
  visionOverride(conversationId: string): Promise<boolean>;
  setVisionOverride(conversationId: string, allowed: boolean): Promise<void>;
  frames(conversationId: string): Promise<FrameRecord[]>;
  frame(conversationId: string, id: string): Promise<string>;
  /** A fresh, small picture of the screen for the live preview; null when it did not change. */
  preview(since: string | null, displayId?: string | null): Promise<(PreviewFrame & { hash: string }) | null>;
  take(): Promise<void>;
  handBack(): Promise<void>;
  /** The stop switch. Returns how many chats it stopped. */
  stopAll(): Promise<number>;
  /** The user did it; `note` goes to the bot. */
  completeHandOff(id: string, note?: string): Promise<void>;
  /** The user skips it; `note` says why. */
  declineHandOff(id: string, note?: string): Promise<void>;
  /** Captures the screen for point and ask; saved in the chat so the bot can see it. */
  pointCapture(conversationId: string, displayId?: string | null): Promise<FrameRecord & { dataUrl: string }>;
  ask(chat: CrewChat, frameId: string, region: PointRegion | null, question: string): Promise<void>;
  /** Adds a picture to the chat's next message (a spot, an area or the whole screen of a capture); returns what waits. */
  addPoint(chat: CrewChat, frameId: string, region: PointRegion | null): Promise<PendingPoint[]>;
  points(conversationId: string): Promise<PendingPoint[]>;
  removePoint(conversationId: string, id: string): Promise<PendingPoint[]>;
  activity(): Promise<ActivityEntry[]>;
  /** Saved routines of computer steps, of one bot or all. */
  steps(botId?: string): Promise<SavedSteps[]>;
  /** `request` is the person's message the steps did: the same request later repeats them. */
  saveSteps(botId: string, name: string, steps: { tool: string; args: Record<string, unknown>; failed?: boolean }[], request?: string): Promise<SavedSteps>;
  renameSteps(id: string, name: string): Promise<void>;
  removeSteps(id: string): Promise<void>;
  /** Runs a routine now, without the model; resolves with what happened. */
  replaySteps(botId: string, id: string): Promise<string>;
  /** The chat open in the app (captures from other apps go to it), or null. */
  focus(chat: CrewChat | null): Promise<void>;
  /** The native helper's state (held keys and input on macOS). */
  helper(): Promise<HelperState>;
  clearActivity(): Promise<void>;
}

/** Events the host module emits to the renderer. */
export type ComputerEvent = "control" | "frame" | "settings" | "recording" | "problem" | "steps" | "pins";
export type { HelperState, LocalApp, Pin, SavedSteps };
