/**
 * The Files feature's types, shared by the host module and the renderer (type-only imports there).
 * No runtime code: the renderer imports this file for its types.
 */

/** A folder the Files view shows: the team folder, a bot's own folder or a channel's folder. */
export type FilesRootKey = "team" | `bot:${string}` | `channel:${string}` | `chat:${string}`;

/**
 * A file a chat names, resolved: inside the chat's folder (shown with the Files viewers), outside
 * it (a path panel), or refused (a key, a credential or a browser profile: never opened here).
 */
export type FilesChatFile =
  | { kind: "inside"; root: FilesRootKey; path: string }
  | { kind: "outside"; path: string; exists: boolean; refused?: true };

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
  /** The id of the copy kept from before this change (text files a run changed), for the changes view. */
  previous?: string;
}

/** A file in a folder listing, newest change first. */
export interface FilesEntry {
  path: string;
  size: number;
  modified: number;
  /** The latest recorded change, when the Files feature saw it; `changes` when its earlier copy is kept. */
  last?: Pick<FilesActivity, "action" | "by" | "at"> & { changes?: boolean };
  /** For a bot's or channel's folder: whether a reply in that chat named this file. */
  shared?: boolean;
  /** An attachment whose original (as the person sent it) is kept, for "Compare with what you sent". */
  original?: boolean;
}

export interface FilesListing {
  root: FilesRootKey;
  label: string;
  files: FilesEntry[];
  /** Folders (team folder only, so empty folders show). */
  folders: string[];
  /** Team folder only: the room it has, in bytes. */
  limit?: number;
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
  | { kind: "table"; path: string; size: number; table: FilesTable; sheet?: string; sheets?: string[]; sheetIndex?: number }
  | { kind: "pdf"; path: string; size: number; pages: number; text: string; /** Each page's text, when the pages could be told apart. */ pageTexts?: string[] }
  | { kind: "docx"; path: string; size: number; blocks: FilesDocBlock[] }
  | { kind: "none"; path: string; size: number; reason: string };

/** Where a bot or channel works: its private folder, or a folder of the user's. */
export interface FilesFolderInfo { kind: "private" | "project"; path: string; recent: string[] }

/** A file before and after its latest kept change. */
export interface FilesChanges { before: string; after: string; at: number; by: FilesActor }

/** A comment on a file, or on one line of it. */
export interface FilesComment {
  id: string;
  root: FilesRootKey;
  path: string;
  line?: number;
  /** The words the comment is about (a passage, table cells or PDF text), found again when the file changes. */
  quote?: string;
  /** What `quote` was taken from: a passage of text, cells of a table, or a page of a PDF. */
  anchor?: FilesCommentAnchor;
  text: string;
  createdAt: number;
  /** open: waits; inserted: put in a message box; resolved: done. */
  state: "open" | "inserted" | "resolved";
}

/** Where a selection comment sits: a passage, table cells, or a page of a PDF. */
export type FilesCommentAnchor = { kind: "passage" } | { kind: "cells" } | { kind: "page"; page: number };

/** The renderer-facing API (`crewFeature<FilesApi>("files")`). */
export interface FilesApi {
  list(root: FilesRootKey): Promise<FilesListing>;
  library(botId: string): Promise<FilesLibraryGroup[]>;
  /** `sheet`: which sheet of a workbook (0 is the first). */
  preview(root: FilesRootKey, path: string, sheet?: number): Promise<FilesPreview>;
  /** The file's full path on this computer, for Copy path. */
  fullPath(root: FilesRootKey, path: string): Promise<string>;
  /** The file before and after its latest kept change, or null when no copy is kept. */
  changes(root: FilesRootKey, path: string): Promise<FilesChanges | null>;
  /** An attachment as the person sent it and as it is now, or null when no original is kept. */
  original(root: FilesRootKey, path: string): Promise<{ before: string; after: string } | null>;
  /** A bot's or channel's working folder and the folders chosen recently. */
  folderInfo(chat: { kind: "bot" | "channel"; id: string }): Promise<FilesFolderInfo>;
  /** A folder picker; null when cancelled. */
  pickFolder(): Promise<string | null>;
  /** Asks before moving a bot or channel to another folder. */
  confirmFolder(chat: { kind: "bot" | "channel"; id: string }, folder: { kind: "private" } | { kind: "project"; path: string }): Promise<boolean>;
  /** Records a folder change (recent folders, the activity log). */
  folderChanged(chat: { kind: "bot" | "channel"; id: string }, folder: { kind: "private" } | { kind: "project"; path: string }): Promise<void>;
  reveal(root: FilesRootKey, path: string | null): Promise<void>;
  open(root: FilesRootKey, path: string): Promise<void>;
  activity(root: FilesRootKey | null): Promise<FilesActivity[]>;
  /** Team folder: copies files the person picks into `folder`. Returns the names added. */
  upload(folder: string): Promise<string[]>;
  /** Team folder: saves dropped bytes as `folder/name`. */
  uploadBytes(folder: string, name: string, bytes: Uint8Array): Promise<string>;
  makeFolder(parent: string, name: string): Promise<string>;
  /** A department's folder of the team files (`departments/<name>`), made when missing. */
  departmentFolder(departmentId: string): Promise<string>;
  rename(path: string, name: string): Promise<string>;
  remove(path: string): Promise<boolean>;
  /** Saves a copy anywhere the person picks; returns where, or null when cancelled. */
  download(root: FilesRootKey, path: string): Promise<string | null>;
  comments(root: FilesRootKey | null): Promise<FilesComment[]>;
  addComment(root: FilesRootKey, path: string, line: number | null, text: string, selection?: { quote: string; anchor: FilesCommentAnchor }): Promise<FilesComment>;
  /** Resolves a path a chat's reply names, against that chat's working folder. */
  chatFile(conversationId: string, chat: { kind: "bot" | "channel"; id: string } | null, path: string): Promise<FilesChatFile>;
  /** A file outside the chat's folder: open it, show it, or save a copy (refused for keys and credentials). */
  outside(conversationId: string, path: string, action: "open" | "reveal" | "save"): Promise<string | null>;
  /** Saves a table (a sheet of a workbook, or a CSV/TSV) as CSV where the person picks. */
  saveTable(root: FilesRootKey, path: string, sheet: number): Promise<string | null>;
  setComment(id: string, state: FilesComment["state"]): Promise<void>;
  removeComment(id: string): Promise<void>;
  setCanEditTeam(botId: string, allowed: boolean): Promise<void>;
}

/** What the feature keeps on a bot: `extensions.files`. */
export interface FilesBotExtension { canEditTeamFiles?: boolean }

export const FILES_FEATURE = "files";
