import type { CrewChat } from "../../../shared.js";
import type { FrameRecord } from "../computer/frames.js";

export type { FrameRecord };

/** The feature's id: IPC channels, data folder and the bots' extensions key. */
export const BOT_BROWSER = "bot-browser";

/**
 * Which browser a bot uses. `own`: a profile only this bot uses. `temporary`: a fresh profile each
 * time, erased when it closes. `chrome`: the user's own Chrome through the extension (the app's
 * browser access, not the built-in browser). Any other value is a shared profile's id (`p-...`).
 */
export type ProfileChoice = "own" | "temporary" | "chrome" | `p-${string}`;

/** A bot's browser setting, saved as `extensions["bot-browser"]` on the bot. */
/** `extensions`: the bot lets extensions installed in its browser profile run (off unless the user turns it on). */
export interface BotBrowserExtension {
  enabled: boolean; profile: ProfileChoice; extensions?: boolean;
  /** False: the bot's browser steps leave no pictures in the chat (Record browser steps off). */
  recordSteps?: false;
}

/** A profile several bots can share. Its sign-ins live in its own folder. */
export interface SharedProfile { id: `p-${string}`; name: string; createdAt: number }

/** Settings that apply to every bot's built-in browser. */
export interface BrowserSettings {
  /** The built-in browser. When off, no bot gets browser tools and running browsers close. */
  enabled: boolean;
  /** Minutes an unused browser stays open; 0 keeps it open until the app quits. */
  idleMinutes: number;
  /** Lets bot browsers open sites on this computer and the local network. The app's own ports stay blocked. */
  allowLocal: boolean;
  /** An unauthenticated SOCKS5 proxy (`socks5://host:port`) for the built-in browser, or null. */
  proxy: string | null;
  /** Shows the bot's page natively (a view of the page over the panel) instead of the live picture. */
  nativePages: boolean;
}

export const IDLE_CHOICES = [3, 5, 10, 15, 30, 60, 0] as const;
export const MAX_SHARED_PROFILES = 20;
export const MAX_PROFILE_NAME = 40;
/** Tabs a bot may have open in one browser; the user's own tabs do not count. */
export const MAX_BOT_TABS = 8;

/** Which browser program runs the built-in browser. */
export type EngineState =
  | { state: "ready"; kind: "chrome" | "chromium" | "custom"; path: string }
  | { state: "missing" }
  | { state: "installing" }
  | { state: "incomplete"; problem: string };

export interface BrowserOverview {
  settings: BrowserSettings;
  engine: EngineState;
  profiles: SharedProfile[];
  /** Bots using each shared profile, by profile id. */
  usedBy: Record<string, string[]>;
  /** The language the built-in browser uses (the system's). */
  language: string;
}

export const PAGE_SIZES = [
  { id: "fill", label: "Fill the panel", width: 0, height: 0, mobile: false },
  { id: "hd", label: "Full HD 1920×1080", width: 1920, height: 1080, mobile: false },
  { id: "desktop", label: "Desktop 1280×800", width: 1280, height: 800, mobile: false },
  { id: "tablet", label: "Tablet 820×1180", width: 820, height: 1180, mobile: true },
  { id: "phone", label: "Phone 390×844", width: 390, height: 844, mobile: true },
] as const;
export type PageSize = (typeof PAGE_SIZES)[number]["id"];
export const ZOOM_LEVELS = [0.5, 0.67, 0.75, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 1.75, 2] as const;

/**
 * Who drives the browser. `connecting` until the page is ready; `idle` when nobody acts; `bot`
 * while a bot's tool runs; `taking` / `waiting` while the user's take waits for that tool to finish;
 * `user` while the user holds it (the bots' browser tools wait).
 */
export type ControlKind = "connecting" | "idle" | "bot" | "taking" | "waiting" | "user";
export interface ControlView {
  state: ControlKind;
  /** The bot acting, or the bot whose action the user waits for. */
  botName?: string;
  action?: string;
  /** The user took control explicitly: it stays theirs until Hand back or 5 minutes without input. */
  kept?: boolean;
  /** A bot waits for the user (a sign-in): its name and what it asks. */
  request?: { id: string; botName: string; reason: string };
}

export interface TabView { id: string; title: string; url: string; loading: boolean; active: boolean; byBot: boolean }

/** Something the page asks for, shown as a card over the live view. */
export type BrowserCard =
  | { kind: "dialog"; id: string; type: "alert" | "confirm" | "prompt" | "beforeunload"; message: string; defaultValue: string }
  | { kind: "file"; id: string; multiple: boolean }
  | { kind: "auth"; id: string; origin: string; realm: string }
  | { kind: "select"; id: string; multiple: boolean; options: { value: string; label: string; selected: boolean; disabled: boolean }[] }
  | { kind: "copied"; id: string; text: string }
  | { kind: "download"; id: string; name: string; path: string }
  | { kind: "passkey"; id: string; site: string }
  | { kind: "blocked"; id: string; host: string; reason: string };

/** A browser's state for its panel. One per profile; bots sharing a profile share it. */
export interface PanelState {
  key: string;
  status: "stopped" | "starting" | "running" | "asleep" | "crashed";
  control: ControlView;
  tabs: TabView[];
  size: PageSize;
  zoom: number;
  cards: BrowserCard[];
  /** The live view's page size in CSS pixels, for mapping clicks. */
  viewport: { width: number; height: number };
  problem?: string;
}

/** A panel's identity for a bot: which browser, and how to name it. */
export interface PanelTarget {
  botId: string;
  /** The browser's key (one per profile); null for the user's own Chrome. */
  key: string | null;
  enabled: boolean;
  profile: ProfileChoice;
  /** `{bot}'s own browser`, `Temporary browser` or `Browser profile: {name}`. */
  title: string;
  /** Other bots that use the same browser. */
  sharedWith: string[];
  /** This bot lets extensions in its browser profile run (they do once every bot on the profile does). */
  extensions: boolean;
  /** The bot's browser steps leave pictures in the chat. */
  recordSteps: boolean;
  state: PanelState | null;
  /** Where the bot's downloads land and its uploads come from. */
  folder: string;
}

export interface ScreencastFrame { key: string; data: string; width: number; height: number; at: number }
export interface CursorMark { key: string; x: number; y: number; at: number }

/** One input event from the live view, in CSS pixels of the page. */
export type BrowserInput =
  | { type: "move" | "down" | "up"; x: number; y: number; button?: "left" | "right" | "middle"; clicks?: number }
  | { type: "wheel"; x: number; y: number; dx: number; dy: number }
  | { type: "keydown" | "keyup"; key: string }
  | { type: "text"; text: string };

export interface SignedInSite { site: string; cookies: number; firstParty: boolean }
export interface SignedInSites { sites: SignedInSite[]; sharedWith: string[] }

/** A local browser profile a sign-in can be copied from: Chromium-family, Firefox or Safari. */
export interface ImportSource { id: string; browser: string; profile: string }
export type ImportResult = { ok: true; count: number; site: string } | { ok: false; reason: ImportFailure; message: string };
export type ImportFailure = "notASite" | "google" | "noSource" | "keyDenied" | "locked" | "unreadable" | "nothingFound" | "noDestination" | "unsupported" | "permission";

/** An extension in a bot's browser profile and the pages of it a person can open. */
export interface ExtensionInfo {
  id: string;
  name: string;
  version: string;
  /** Running in the browser now (a background page or worker is up). */
  running: boolean;
  pages: { kind: "popup" | "options" | "page"; path: string }[];
}

/** The image under a point of the live page, for the image menu. */
export interface ImageAtPoint { src: string; name: string }
export type ImageAction = "copy" | "save" | "open";

/** Where the live area of a panel is, in the app window's CSS pixels; null hides the native page. */
export interface PaneBounds { x: number; y: number; width: number; height: number }
/** The native page of one browser, for its panel: what it shows, or why it can't. */
export interface PaneState {
  key: string;
  url: string | null;
  /** The site refuses to be shown inside another app (X-Frame-Options or CSP frame-ancestors). */
  refused: string | null;
}

/** The renderer-facing actions (`crewFeature<BotBrowserApi>("bot-browser")`). */
export interface BotBrowserApi {
  overview(): Promise<BrowserOverview>;
  setSettings(change: Partial<BrowserSettings>): Promise<BrowserOverview>;
  /** Downloads Playwright's Chromium when no browser is installed. */
  install(): Promise<BrowserOverview>;
  setBot(botId: string, change: Partial<Omit<BotBrowserExtension, "recordSteps">> & { recordSteps?: boolean }): Promise<PanelTarget>;
  createProfile(name: string): Promise<SharedProfile>;
  renameProfile(id: string, name: string): Promise<void>;
  deleteProfile(id: string): Promise<void>;
  target(botId: string): Promise<PanelTarget>;
  /** Starts the bot's browser (or wakes it after it closed for being unused). */
  open(botId: string): Promise<PanelState>;
  /** The live view watches (`on`) or stops; `fill` is the panel's size for the Fill page size. */
  watch(botId: string, on: boolean, fill?: { width: number; height: number }): Promise<PanelState | null>;
  take(botId: string): Promise<void>;
  handBack(botId: string): Promise<void>;
  declineRequest(botId: string, id: string): Promise<void>;
  /** `stale` when a bot had the browser, so nothing was sent. */
  input(botId: string, event: BrowserInput): Promise<"ok" | "stale">;
  address(botId: string, text: string): Promise<"ok" | "stale">;
  history(botId: string, action: "back" | "forward" | "reload" | "stop"): Promise<"ok" | "stale">;
  newTab(botId: string): Promise<"ok" | "stale">;
  selectTab(botId: string, tabId: string): Promise<"ok" | "stale">;
  closeTab(botId: string, tabId: string): Promise<"ok" | "stale">;
  setSize(botId: string, size: PageSize, fill?: { width: number; height: number }): Promise<void>;
  setZoom(botId: string, zoom: number): Promise<void>;
  typeText(botId: string, text: string): Promise<"ok" | "stale">;
  /** Types into the focused field. Never logged, saved, or shown to a bot. */
  typeSecret(botId: string, secret: string): Promise<"ok" | "stale">;
  answer(botId: string, cardId: string, answer: { accept?: boolean; text?: string; values?: string[]; username?: string; password?: string }): Promise<void>;
  /** Opens the system file picker for a page's file request; only the files the user picks reach the page. */
  chooseFiles(botId: string, cardId: string): Promise<void>;
  reconnect(botId: string): Promise<PanelState | null>;
  restart(botId: string): Promise<PanelState>;
  sites(botId: string): Promise<SignedInSites>;
  signOut(botId: string, site: string | null): Promise<SignedInSites>;
  importSources(): Promise<ImportSource[]>;
  importSignIn(botId: string, sourceId: string, site: string): Promise<ImportResult>;
  openFolder(botId: string): Promise<void>;
  steps(conversationId: string): Promise<FrameRecord[]>;
  step(conversationId: string, id: string): Promise<string>;
  /** Saves a chat's browser steps (pictures and steps.jsonl) as a .tar the user names. */
  exportSteps(conversationId: string): Promise<string | null>;
  /** Point at page: saves the live page as a picture of the chat and asks the bot about part of it. */
  pointCapture(botId: string): Promise<FrameRecord & { dataUrl: string }>;
  ask(chat: CrewChat, frameId: string, region: { x: number; y: number; width: number; height: number } | null, question: string): Promise<void>;
  /** What a pick of the page tells the bot (the part and the picture), to go with the next message as a chip. */
  pointNote(chat: CrewChat, frameId: string, region: { x: number; y: number; width: number; height: number } | null): Promise<string>;
  /** Saves the person's drawing over a page picture (a PNG, base64) as its own picture; returns the line for the message. */
  drawingNote(chat: CrewChat, frameId: string, png: string): Promise<string>;
  /** Opens (or closes) the floating always-on-top window of a bot's browser. */
  pip(botId: string, open: boolean): Promise<string[]>;
  /** The bots whose browser floats in its own window now. */
  pipOpen(): Promise<string[]>;
  /** Places the native page over the panel's live area, or hides it (null). */
  pane(botId: string, bounds: PaneBounds | null): Promise<PaneState | null>;
  extensions(botId: string): Promise<ExtensionInfo[]>;
  openExtension(botId: string, id: string, path: string): Promise<"ok" | "stale">;
  imageAt(botId: string, x: number, y: number): Promise<ImageAtPoint | null>;
  /** Copies, saves (into the bot's folder; the saved path) or opens an image of the page. */
  image(botId: string, src: string, action: ImageAction): Promise<string | null>;
  /** The system folder picker for a Firefox profile or a folder holding Safari's cookie file. */
  pickImportFolder(): Promise<ImportSource | null>;
}

/**
 * Events the host emits: `overview`, `panel` (PanelState), `frame` (ScreencastFrame), `cursor` (CursorMark),
 * `step` (FrameRecord), `pip` (bot ids with a floating window), `pane` (PaneState).
 */
export type BotBrowserEvent = "overview" | "panel" | "frame" | "cursor" | "step" | "pip" | "pane";
