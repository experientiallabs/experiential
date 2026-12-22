import type { SandboxIsolation } from "./sandbox.js";

export type { SandboxIsolation };

/** A folder of this computer shared into private desktops, at `/shared/<its name>`. */
export interface SharedFolder { path: string; readOnly: boolean }

/** Settings for every private desktop. Memory and CPUs are fixed (4 GB, 2 CPUs each). */
export interface DesktopSettings {
  isolation: SandboxIsolation;
  /** Stop a desktop after this many minutes without use; never while a bot is working in it. 5 to 1,440. */
  idleMinutes: number;
  /** Extra shared folders by desktop key (a bot id, or "shared"). */
  folders: Record<string, SharedFolder[]>;
  /** Bots whose desktop removal started and has not finished (an app quit or crash cut it short); resumed at start. */
  pendingRemovals?: string[];
  /** Desktop keys the idle stop leaves running (a bot's "Keep its desktop running"). */
  keepRunning?: string[];
}

export type DesktopState =
  | "not-created" | "building" | "creating" | "starting" | "running" | "stopping" | "stopped" | "restarting"
  | "removing" | "paused" | "needs-attention" | "not-managed";

/** A long step's progress: the image build counts steps. */
export interface DesktopProgress { label: string; step?: number; of?: number }

export interface DesktopRuntimeInfo { name: string; version: string }

/** One desktop as the Screen tab shows it. */
export interface DesktopStatus {
  /** The bot's id, or "shared" when every bot uses one desktop. */
  key: string;
  container: string;
  isolation: SandboxIsolation;
  runtime: DesktopRuntimeInfo | null;
  /** Whether the current desktop image is built. */
  imageBuilt: boolean;
  image: string;
  baseImage: string;
  state: DesktopState;
  /** Running and answering (screen and viewer server up). */
  ready: boolean;
  /** A bot is working in it or a viewer window is open. */
  inUse: boolean;
  viewerOpen: boolean;
  /** Plain sentences, each one thing to fix (most by Replace). */
  problems: string[];
  /** The durable folder on this computer, at /work inside. Survives Replace. */
  folder: string;
  /** Extra shared folders as set, and whether the running desktop already has them. */
  folders: SharedFolder[];
  foldersApplied: boolean;
  /** "Stopped after inactivity to save resources." when the idle stop stopped it. */
  note: string | null;
  /** The idle stop leaves this desktop running. */
  keepRunning: boolean;
  progress: DesktopProgress | null;
}

/** A row of the desktops list. */
export interface DesktopInventoryRow {
  container: string;
  key: string | null;
  /** The bot it belongs to, "Every bot" for the shared one, or null when not made by this app. */
  owner: string | null;
  state: DesktopState;
  managed: boolean;
  inUse: boolean;
}

export interface DesktopOverview {
  settings: DesktopSettings;
  runtime: DesktopRuntimeInfo | null;
  /** "simulated" in tests. */
  host: string;
  image: string;
  baseImage: string;
  imageBuilt: boolean;
  /** The image build in progress, if any. */
  building: DesktopProgress | null;
  rows: DesktopInventoryRow[];
  /** At most this many per-bot desktops (4 GB, 2 CPUs each). */
  max: number;
}

export interface DesktopThumbnail { dataUrl: string; width: number; height: number; hash: string }

export type DesktopAction = "create" | "start" | "stop" | "replace" | "remove";

/** The renderer-facing actions of the private desktop feature (`crewFeature<SandboxDesktopApi>("sandbox-desktop")`). */
export interface SandboxDesktopApi {
  overview(): Promise<DesktopOverview>;
  /** Looks for Docker or Podman again. */
  checkAgain(): Promise<DesktopOverview>;
  /** Builds the desktop image (one time). Progress arrives as `progress` events. */
  prepareImage(): Promise<DesktopOverview>;
  /** The command that builds the image, to show the person. */
  buildCommand(): Promise<string>;
  status(botId: string): Promise<DesktopStatus>;
  act(botId: string, action: DesktopAction): Promise<DesktopStatus>;
  /** Deletes a desktop from the list by container name (not while a bot works in it). */
  removeContainer(container: string): Promise<DesktopOverview>;
  /** Opens the viewer window; `watchOnly` starts it without control. */
  openViewer(botId: string, watchOnly?: boolean): Promise<void>;
  /** Two desktops side by side, watch-only until one is taken. */
  openTwo(firstBotId: string, secondBotId: string): Promise<void>;
  closeViewer(botId: string): Promise<void>;
  /** A small picture of the desktop; null when it did not change since `since`. */
  thumbnail(botId: string, since: string | null): Promise<DesktopThumbnail | null>;
  setSettings(change: { isolation?: SandboxIsolation; idleMinutes?: number }): Promise<DesktopOverview>;
  /** Keeps a bot's desktop running through the idle stop, or lets it stop again. */
  setKeepRunning(botId: string, on: boolean): Promise<DesktopStatus>;
  /** Asks for a folder with the system dialog and shares it; null when the person cancels. */
  addFolder(botId: string, readOnly: boolean): Promise<DesktopStatus | null>;
  setFolderAccess(botId: string, path: string, readOnly: boolean): Promise<DesktopStatus>;
  removeFolder(botId: string, path: string): Promise<DesktopStatus>;
  openFolder(botId: string): Promise<void>;
}

/** Events: `status` ({ key }), `progress` ({ key, progress }), `overview` (). */
export type SandboxDesktopEvent = "status" | "progress" | "overview";
