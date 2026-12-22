/**
 * The operating-system side of Crew's updater. The Electron adapter (`electron.ts`) implements it;
 * tests use a fake.
 */
export interface UpdatesPlatform {
  /** The running app's version. */
  version(): string;
  platform: string;
  arch: string;
  /** The running AppImage's path (Linux AppImage installs), else null. */
  appImage: string | null;
  /** Seconds since the person last used the keyboard or mouse. */
  idleSeconds(): number;
  /** When the window was hidden, minimized or lost focus; null while it is shown and focused. */
  awaySince(): number | null;
  /** Called when the computer wakes from sleep. */
  onResume(listener: () => void): void;
  /** Opens a file with the system's handler (the disk image, the package installer). */
  openPath(path: string): Promise<void>;
  /** Starts this executable again and quits the running one. */
  relaunch(executable: string): void;
  /** Keeps the computer from sleeping while an update downloads (true), then lets it (false). */
  holdAwake?(on: boolean): void;
}

let current: UpdatesPlatform | null = null;
export function attachUpdatesPlatform(platform: UpdatesPlatform | null): void { current = platform; }
export function updatesPlatform(): UpdatesPlatform | null { return current; }
