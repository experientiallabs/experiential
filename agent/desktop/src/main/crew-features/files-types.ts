/**
 * The Files feature's types, shared by the host module and the renderer (type-only imports there).
 * No runtime code: the renderer imports this file for its types.
 */

/** A folder the Files view shows: the team folder, a bot's own folder or a channel's folder. */
export type FilesRootKey = "team" | `bot:${string}` | `channel:${string}`;

/** Who made a change: the person, or a bot (with the channel it worked in, if any). */
export type FilesActor = { kind: "person" } | { kind: "bot"; id: string; name: string };

export type FilesAction = "created" | "changed" | "deleted" | "uploaded" | "renamed" | "folder";

/** One change in a folder, newest last in the log. */
export interface FilesActivity {
  id: string;
  at: number;
  root: FilesRootKey;
  path: string;
  action: FilesAction;
  by: FilesActor;
  /** For a rename: the old path. */
  from?: string;
  /** The conversation the change happened in, for a bot's change. */
  conversationId?: string;
}

/** A file in a folder listing, newest change first. */
export interface FilesEntry {
  path: string;
  size: number;
  modified: number;
  /** The latest recorded change, when the Files feature saw it. */
  last?: Pick<FilesActivity, "action" | "by" | "at">;
}

export interface FilesListing {
  root: FilesRootKey;
  label: string;
  files: FilesEntry[];
  /** Folders (team folder only, so empty folders show). */
  folders: string[];
  /** The listing stopped at its depth or count limit. */
  truncated: boolean;
}

/** A group of a bot's Library: its own folder, or files it changed in a channel's folder. */
export interface FilesLibraryGroup { root: FilesRootKey; label: string; files: FilesEntry[] }

export type FilesTable = { rows: string[][]; totalRows: number; columns: number; truncated: boolean };
export type FilesDocBlock = { text: string; heading?: number };

/** What the preview pane shows for one file. */
export type FilesPreview =
  | { kind: "text" | "markdown" | "code" | "html"; path: string; size: number; text: string; language: string }
  | { kind: "image"; path: string; size: number; dataUrl: string }
  | { kind: "table"; path: string; size: number; table: FilesTable; sheet?: string; sheets?: string[] }
  | { kind: "pdf"; path: string; size: number; pages: number; text: string }
  | { kind: "docx"; path: string; size: number; blocks: FilesDocBlock[] }
  | { kind: "none"; path: string; size: number; reason: string };

/** A comment on a file, or on one line of it. */
export interface FilesComment {
  id: string;
  root: FilesRootKey;
  path: string;
  line?: number;
  text: string;
  createdAt: number;
  /** open: waits; inserted: put in a message box; resolved: done. */
  state: "open" | "inserted" | "resolved";
}

/** The renderer-facing API (`crewFeature<FilesApi>("files")`). */
export interface FilesApi {
  list(root: FilesRootKey): Promise<FilesListing>;
  library(botId: string): Promise<FilesLibraryGroup[]>;
  preview(root: FilesRootKey, path: string): Promise<FilesPreview>;
  reveal(root: FilesRootKey, path: string | null): Promise<void>;
  open(root: FilesRootKey, path: string): Promise<void>;
  activity(root: FilesRootKey | null): Promise<FilesActivity[]>;
  /** Team folder: copies files the person picks into `folder`. Returns the names added. */
  upload(folder: string): Promise<string[]>;
  /** Team folder: saves dropped bytes as `folder/name`. */
  uploadBytes(folder: string, name: string, bytes: Uint8Array): Promise<string>;
  makeFolder(parent: string, name: string): Promise<string>;
  rename(path: string, name: string): Promise<string>;
  remove(path: string): Promise<boolean>;
  /** Saves a copy anywhere the person picks; returns where, or null when cancelled. */
  download(root: FilesRootKey, path: string): Promise<string | null>;
  comments(root: FilesRootKey | null): Promise<FilesComment[]>;
  addComment(root: FilesRootKey, path: string, line: number | null, text: string): Promise<FilesComment>;
  setComment(id: string, state: FilesComment["state"]): Promise<void>;
  removeComment(id: string): Promise<void>;
  setCanEditTeam(botId: string, allowed: boolean): Promise<void>;
}

/** What the feature keeps on a bot: `extensions.files`. */
export interface FilesBotExtension { canEditTeamFiles?: boolean }

export const FILES_FEATURE = "files";
