import type { CrewChat } from "../../../shared.js";
import type { ActivityEntry, ComputerControlState } from "./control.js";
import type { FrameRecord } from "./frames.js";
import type { SandboxStatus } from "./sandbox.js";
import type { ComputerPermissions, ComputerPlace, DisplayInfo } from "./types.js";

export type { ActivityEntry, ComputerControlState, ComputerPermissions, ComputerPlace, DisplayInfo, FrameRecord, SandboxStatus };

/** A bot's computer setting, saved as `extensions.computer` on the bot. */
export interface ComputerExtension { place: ComputerPlace; /** The display the bot looks at first (its id); the main one when absent. */ display?: string }

/** Settings that apply to every bot. Computer use starts off: the user turns it on. */
export interface ComputerSettings { enabled: boolean; keepAwake: boolean }

export interface ComputerOverview {
  settings: ComputerSettings;
  permissions: ComputerPermissions;
  control: ComputerControlState;
  /** The global stop shortcut, as Electron writes it, and whether it is registered. */
  shortcut: { accelerator: string; registered: boolean };
  /** "stub" in tests: the screen is simulated. */
  driver: "mac" | "stub";
  displays: DisplayInfo[];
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
  frames(conversationId: string): Promise<FrameRecord[]>;
  frame(conversationId: string, id: string): Promise<string>;
  /** A fresh, small picture of the screen for the live preview; null when it did not change. */
  preview(since: string | null, displayId?: string | null): Promise<(PreviewFrame & { hash: string }) | null>;
  take(): Promise<void>;
  handBack(): Promise<void>;
  /** The stop switch. Returns how many chats it stopped. */
  stopAll(): Promise<number>;
  completeHandOff(id: string): Promise<void>;
  declineHandOff(id: string): Promise<void>;
  /** Captures the screen for point and ask; saved in the chat so the bot can see it. */
  pointCapture(conversationId: string, displayId?: string | null): Promise<FrameRecord & { dataUrl: string }>;
  ask(chat: CrewChat, frameId: string, region: PointRegion | null, question: string): Promise<void>;
  activity(): Promise<ActivityEntry[]>;
  clearActivity(): Promise<void>;
}

/** Events the host module emits to the renderer. */
export type ComputerEvent = "control" | "frame" | "settings";
