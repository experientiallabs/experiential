/**
 * Putting a turn's files back (the `chat` feature, `activityPart` in main/crew/chat/activity.ts).
 * Before a bot writes or edits a file, the host keeps a copy of it as it was; the renderer calls
 * these through `crewFeature<ActivityApi>("chat")`.
 */

/** Why a file the turn touched cannot be put back. */
export type SnapshotGap = "too-large" | "run-limit" | "unreadable" | "outside";

/** One file a turn wrote or edited, as the host saw it before the first change. */
export interface TurnFile {
  /** Inside the conversation's working folder, with forward slashes (as the tool gave it when `gap` is "outside"). */
  path: string;
  /** The file was there before the turn changed it (false: the turn created it). */
  existed: boolean;
  /** Its size before the change, in bytes (0 for a new file). */
  bytes: number;
  /** Its content now differs from the copy (false: the tool was declined or wrote the same bytes). */
  changed: boolean;
  /** Present when no copy was kept, so this file cannot be put back. */
  gap?: SnapshotGap;
}

export interface TurnChanges {
  runId: string;
  files: TurnFile[];
  /** Shell commands the turn asked to run: their effects cannot be undone. */
  commands: string[];
  /** "put-back": the files are as they were before the turn, and `redoChanges` brings the turn's versions back. */
  state: "none" | "changed" | "put-back";
}

/** What putting back (or redoing) did, by path. */
export interface PutBackResult {
  restored: string[];
  deleted: string[];
  /** Files left as they are, with the reason. */
  skipped: { path: string; reason: string }[];
}

export interface ActivityApi {
  /** The files `runId` wrote or edited, with a copy kept of each. */
  turnChanges(conversationId: string, runId: string): Promise<TurnChanges>;
  /** Restores every file of `runId` to its copy from before the turn (deleting files it created). Refused while the chat works. */
  putBack(conversationId: string, runId: string): Promise<PutBackResult>;
  /** Undoes `putBack`: restores the versions the turn left. Refused while the chat works. */
  redoChanges(conversationId: string, runId: string): Promise<PutBackResult>;
}
