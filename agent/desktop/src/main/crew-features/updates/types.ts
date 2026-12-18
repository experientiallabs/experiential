// Types shared by the updater's host module and its renderer screens. No runtime imports here: the
// renderer bundle reads this file for types only.

export type InstallKind = "appimage" | "deb" | "dmg";
export interface ReleaseNote { version: string; name: string; body: string; publishedAt: string | null; url: string | null }

export interface UpdatePrefs {
  /** Check at start, every 6 hours and on wake, and download what it finds. */
  auto: boolean;
  /** Install a downloaded AppImage update while the person is away and no bot is working. */
  idleInstall: boolean;
}

export type UpdatePhase = "idle" | "checking" | "up-to-date" | "available" | "downloading" | "ready" | "installing" | "opened" | "error";
export type UpdateStage = "check" | "download" | "verify" | "install";

/** A failure, as a locale key the window translates, and the system's own words when there are any. */
export interface UpdateProblem { stage: UpdateStage; key: string; detail?: string }

/** What the Updates section, the sidebar row and the dialogs read. */
export interface UpdateStatus {
  current: string;
  phase: UpdatePhase;
  /** The update on offer (available, downloading, ready, installing, opened, or the one that failed). */
  latest: ReleaseNote | null;
  /** 0 to 1 while downloading. */
  progress: number | null;
  problem: UpdateProblem | null;
  lastCheck: number | null;
  prefs: UpdatePrefs;
  /** How this install updates; null where no installer is published for this computer. */
  kind: InstallKind | null;
  /** Notes to show in the What's new dialog, or null. */
  whatsNew: ReleaseNote | null;
  /** Earlier releases from the last feed read, newest first. */
  past: ReleaseNote[];
}

/** What the window calls in the host. */
export interface UpdatesApi {
  status(): Promise<UpdateStatus>;
  check(): Promise<UpdateStatus>;
  download(): Promise<UpdateStatus>;
  install(): Promise<UpdateStatus>;
  setPrefs(prefs: Partial<UpdatePrefs>): Promise<UpdateStatus>;
  dismissProblem(): Promise<UpdateStatus>;
  openWhatsNew(): Promise<UpdateStatus>;
  dismissWhatsNew(): Promise<UpdateStatus>;
}
