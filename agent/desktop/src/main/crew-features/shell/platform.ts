import type { CredentialEncryption } from "../../credentials.js";
import type { DesktopEvent, ToolApproval } from "../../../shared.js";
import type { TrayAction, TrayItem } from "./tray.js";

/** What the system said to a test banner. */
export type NotificationTest = { shown: true } | { shown: false; reason: "unsupported" | "timeout" | "failed"; error?: string };

/**
 * The operating-system side of Crew's shell: banners, the dock badge, the tray, login items, the power
 * blocker, file dialogs and the window. The Electron adapter (`electron.ts`) implements it; tests use a fake.
 */
export interface ShellPlatform {
  /** A system banner; null when the system shows none. */
  showNotification(banner: { title: string; body: string; silent: boolean }, onClick: () => void): { close(): void } | null;
  /**
   * A test banner, and what the system said within 8 seconds: shown, or refused with its reason
   * (`unsupported`, `timeout`, or `failed` with the system's own text). Without it, Send test only raises a banner.
   */
  testNotification?(banner: { title: string; body: string; silent: boolean }): Promise<NotificationTest>;
  setBadge(count: number): void;
  /** Shows the tray or menu bar item with this menu, or removes it (null). */
  setTray(menu: { items: TrayItem[]; tooltip: string; attention: boolean } | null, act: (action: TrayAction) => void): void;
  /** Whether this install can be opened at login (packaged builds). */
  loginSupported(): boolean;
  setOpenAtLogin(open: boolean): void;
  keepAwake(on: boolean): void;
  onBattery(): boolean;
  onPowerChange(listener: () => void): void;
  /** Shows and focuses the window. */
  showWindow(): void;
  windowFocused(): boolean;
  onWindowFocus(listener: () => void): void;
  /** Stops one conversation's run. */
  /** Stops a run; `graceMs` is how long the runner gets after being asked before it is signalled. */
  stop(conversationId: string, graceMs?: number): Promise<void>;
  /** Conversations with a run in progress or waiting for a slot. */
  working(): string[];
  slots(): { active: number; queued: number; limit: number };
  workingDirectory(conversationId: string): Promise<string>;
  approvals(): ToolApproval[];
  encryption: CredentialEncryption;
  /** A save dialog; resolves to the chosen path or null. */
  chooseSavePath(defaultName: string, filters: Array<{ name: string; extensions: string[] }>): Promise<string | null>;
  chooseOpenPath(filters: Array<{ name: string; extensions: string[] }>): Promise<string | null>;
  openPath(path: string): Promise<void>;
  /** Shows a file in the system's file manager; without it the file's folder opens. */
  revealPath?(path: string): void;
  openSystemNotificationSettings(): Promise<void>;
  copy(text: string): void;
  about(): { version: string; electron: string; chrome: string; node: string; platform: string };
  systemLocale(): string;
  systemUserName(): string;
  /** Sends an app event to the window (open settings, for example). */
  emit(event: DesktopEvent): void;
  quit(): void;
  /** True when first-run setup is turned off for this install (`EXP_CODE_DESKTOP_ONBOARDING=off`). */
  onboardingOff: boolean;
}

let current: ShellPlatform | null = null;
/** Set once by the app before the Crew features start. */
export function attachShellPlatform(platform: ShellPlatform | null): void { current = platform; }
export function shellPlatform(): ShellPlatform {
  if (!current) throw new Error("Crew's shell is not attached to the app yet.");
  return current;
}
export function hasShellPlatform(): boolean { return current !== null; }
