import { randomUUID } from "node:crypto";
import { recordDecision } from "./crew/decisions.js";
import { readFileSync } from "node:fs";
import { mkdir, readFile } from "node:fs/promises";
import { dirname } from "node:path";
import { ALLOWLIST_ENTRY_LIMIT, ALLOWLIST_LIMIT, APPROVAL_LEVELS, type ApprovalLevel, type ApprovalSettings } from "../crew-chat-cards-types.js";
import type { ApprovalOutcome, ConnectorId, Conversation, ToolApproval, ToolDecision, ToolGrant, ToolRequest } from "../shared.js";
import { scrubSecrets } from "../../../src/runner/secret-scrub.js";
import { commandFloorReason } from "./command-floor.js";
import { readsOwnFolder } from "./own-reads.js";
import { writeJson } from "./storage.js";
import type { AutoReviewer } from "./auto-review.js";

/** `configHash` is the connector account's configuration: an "always" grant holds only while it is unchanged. */
type ScopedRequest = ToolRequest & ({ provider: "local"; connectionId?: never; configHash?: never } | { provider: ConnectorId; connectionId: string; configHash?: string });
export type ConfirmTool = (request: ScopedRequest, signal: AbortSignal) => Promise<boolean>;

interface Pending {
  review: ToolApproval;
  key: string;
  request: ScopedRequest;
  runId: string | null;
  /** `outcome` null: let through by a changed level or allowlist, which leaves no settled line. */
  finish(approved: boolean, outcome: ApprovalOutcome | null): void;
}
/** Which run a request belongs to, and who hears how its card ended (the transcript's settled line). */
export interface ConfirmOptions {
  runId?: string;
  settled?(outcome: ApprovalOutcome, review: ToolApproval): void;
}
const MAX_GRANTS = 2_000;

export interface ToolApprovalsOptions {
  /** Where each chat's approval level and command allowlist are kept; in memory only when absent. */
  file?: string;
}

/** Local tools that change files, which Auto-accept edits allows. */
export const EDIT_TOOLS: readonly string[] = ["write", "edit"];
/**
 * Local tools that touch nothing outside the conversation: asking the person a question and keeping the
 * bot's own plan. They never ask for approval, at any level (a gate on them only trains people to click
 * Allow without reading).
 */
export const NO_APPROVAL_TOOLS: readonly string[] = ["ask_user", "todo_write"];
/** The local tool that runs commands, which the allowlist applies to. */
export const COMMAND_TOOL = "bash";
// Anything that could chain, redirect or substitute a second command after an allowed prefix.
const COMMAND_CONTROL = /[;&|`$<>(){}\n\r\\]/;

/**
 * Whether a command runs without asking under an allowlist: exactly an entry, or an entry followed by a
 * space and more words with no way to chain another command. An entry that itself chains (`npm test &&
 * npm run lint`) only ever matches exactly.
 */
export function allowlisted(command: unknown, allowlist: readonly string[]): boolean {
  if (typeof command !== "string") return false;
  const text = command.trim();
  if (!text) return false;
  if (allowlist.includes(text)) return true;
  if (COMMAND_CONTROL.test(text)) return false;
  return allowlist.some((entry) => !COMMAND_CONTROL.test(entry) && (text === entry || text.startsWith(`${entry} `)));
}

/** Checked allowlist entries: one line each, trimmed (a plain prefix's spaces collapsed), deduplicated. */
export function checkedAllowlist(value: unknown): string[] {
  if (!Array.isArray(value)) throw new Error("The allowlist must be a list of commands.");
  const entries = [...new Set(value.map((entry) => {
    if (typeof entry !== "string") return "";
    const text = entry.trim();
    return COMMAND_CONTROL.test(text) ? text : text.replace(/\s+/g, " ");
  }))].filter(Boolean);
  if (entries.length > ALLOWLIST_LIMIT) throw new Error(`Allow at most ${ALLOWLIST_LIMIT} commands.`);
  for (const entry of entries) {
    if (entry.length > ALLOWLIST_ENTRY_LIMIT || /[\n\r\0]/.test(entry)) throw new Error(`Each allowed command is one line of up to ${ALLOWLIST_ENTRY_LIMIT.toLocaleString("en")} characters.`);
  }
  return entries;
}

/**
 * Who decides a conversation's approval level instead of the conversation itself: in Crew, the bot
 * whose chat, thread or channel turn it is. `save` changes the bot's own settings.
 */
export interface ApprovalOwner {
  id: string;
  name: string;
  level: ApprovalLevel;
  allowlist: string[];
  save(change: { level?: ApprovalLevel; allowlist?: string[] }): Promise<void>;
  /** The person let this bot send on their behalf without asking (connector writes that leave the computer). */
  sendWithoutAsking?: boolean;
}

/** A copy of a value with every string, keys included, scrubbed of credential-shaped text: what a card may show. */
export function scrubbedValue(value: unknown): unknown {
  if (typeof value === "string") return scrubSecrets(value).text;
  if (Array.isArray(value)) return value.map(scrubbedValue);
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([key, entry]) => [scrubSecrets(key).text, scrubbedValue(entry)]));
  return value;
}

/** Whether a tool's name says it sends something (`slack_send_message`): never allowed for a whole request. */
export function sendsByName(tool: string): boolean {
  return tool.toLowerCase().split(/[^a-z0-9]+/).some((word) => ["send", "post", "reply", "publish", "email"].includes(word));
}

/** A command under the safety floor is asked every time, at every level: the request carries `destructive`. */
export function withFloor<T extends ToolRequest>(request: T): T {
  if (request.sensitive || (request.provider !== "local" && !request.provider.startsWith("crew-"))) return request;
  return commandFloorReason(request.arguments.command) ? { ...request, sensitive: "destructive" } : request;
}

interface SavedSettings { chats: Record<string, { level: ApprovalLevel; allowlist: string[] }>; fullAccessConfirmed: boolean }

/** Grants live in the desktop host. Only the trusted app window can approve the visible request. */
export class ToolApprovals {
  private grants = new Map<string, Set<string>>();
  /** "Allow for this request" grants, by run: they end with the run. */
  private turnGrants = new Map<string, Set<string>>();
  private pending = new Map<string, Pending>();
  /** The bot whose level and allowlist cover a conversation (Crew); a conversation without one keeps its own. */
  owner: (conversationId: string) => ApprovalOwner | null = () => null;
  /** Reviews a call at "Review for me"; without one that level asks like "Auto-accept edits". */
  reviewer: AutoReviewer | null = null;
  private chats = new Map<string, { level: ApprovalLevel; allowlist: string[] }>();
  private fullAccessConfirmed = false;
  private saving: Promise<void> = Promise.resolve();
  private file: string | undefined;
  constructor(private changed: () => void, options: ToolApprovalsOptions = {}) {
    this.file = options.file;
    if (this.file) this.load(this.file);
  }

  private load(file: string): void {
    let saved: Partial<SavedSettings>;
    try { saved = JSON.parse(readFileSync(file, "utf8")) as Partial<SavedSettings>; } catch { return; }
    this.fullAccessConfirmed = saved.fullAccessConfirmed === true;
    for (const [id, entry] of Object.entries(saved.chats ?? {})) {
      if (!APPROVAL_LEVELS.includes(entry?.level)) continue;
      try { this.chats.set(id, { level: entry.level, allowlist: checkedAllowlist(entry.allowlist ?? []) }); } catch { /* A hand-edited entry that no longer checks out asks again. */ }
    }
  }

  private save(): Promise<void> {
    const file = this.file;
    if (!file) return Promise.resolve();
    const value: SavedSettings = { chats: Object.fromEntries(this.chats), fullAccessConfirmed: this.fullAccessConfirmed };
    this.saving = this.saving.catch(() => {}).then(async () => {
      await mkdir(dirname(file), { recursive: true, mode: 0o700 });
      await writeJson(file, value);
    });
    return this.saving;
  }

  /** A chat's approval level and allowlist: its owner's, else its own ("Ask for approval" and none until changed). */
  settings(chatId: string): ApprovalSettings {
    const owner = this.owner(chatId);
    const entry = owner ?? this.chats.get(chatId);
    return { level: entry?.level ?? "ask", allowlist: [...entry?.allowlist ?? []], fullAccessConfirmed: this.fullAccessConfirmed,
      ...(owner ? { owner: { id: owner.id, name: owner.name } } : {}) };
  }

  /** Sets a chat's level. Full access needs `confirmed` until the user has confirmed it once. Waiting requests the new level allows run. */
  async setLevel(chatId: string, level: ApprovalLevel, confirmed = false): Promise<ApprovalSettings> {
    if (!APPROVAL_LEVELS.includes(level)) throw new Error("Unknown approval level.");
    if (level === "full" && !this.fullAccessConfirmed) {
      if (!confirmed) throw new Error("Confirm Full access before turning it on.");
      this.fullAccessConfirmed = true;
    }
    const owner = this.owner(chatId);
    if (owner) await owner.save({ level });
    else this.chats.set(chatId, { level, allowlist: this.chats.get(chatId)?.allowlist ?? [] });
    // A Full access confirm is saved even when the owner keeps the level.
    await this.save();
    this.refresh();
    return this.settings(chatId);
  }

  /** Replaces a chat's command allowlist. */
  async setAllowlist(chatId: string, prefixes: unknown): Promise<ApprovalSettings> {
    const allowlist = checkedAllowlist(prefixes);
    const owner = this.owner(chatId);
    if (owner) await owner.save({ allowlist });
    else {
      this.chats.set(chatId, { level: this.chats.get(chatId)?.level ?? "ask", allowlist });
      await this.save();
    }
    this.refresh();
    return this.settings(chatId);
  }

  /** Whether a chat's level or allowlist lets a request run without asking. A sensitive request never runs without asking. */
  private allowed(chatId: string, request: ToolRequest): boolean {
    if (request.sensitive === "outbound" && this.owner(chatId)?.sendWithoutAsking) return true;
    if (request.sensitive) return false;
    // A plain read of the bot's own folder (its SOUL.md, skills, memory, conversations) never asks.
    if (request.provider === "local" && request.tool === COMMAND_TOOL && readsOwnFolder(request.arguments.command, request.account)) return true;
    const entry = this.owner(chatId) ?? this.chats.get(chatId);
    if (!entry) return false;
    if (entry.level === "full") return true;
    if (request.provider !== "local") return false;
    if ((entry.level === "edits" || entry.level === "auto") && EDIT_TOOLS.includes(request.tool)) return true;
    return request.tool === COMMAND_TOOL && allowlisted(request.arguments.command, entry.allowlist);
  }

  /** Runs the waiting requests that their settings now allow: after a level or allowlist change, here or on a bot. */
  refresh(): void {
    let released = false;
    for (const entry of this.pending.values()) {
      if (this.allowed(entry.review.conversationId, entry.review.sensitive ? entry.review : entry.request)) { entry.finish(true, null); released = true; }
    }
    if (released) this.changed();
  }

  /** Removes and returns a chat's own saved level and allowlist, for an owner that takes them over. */
  async takeChat(chatId: string): Promise<{ level: ApprovalLevel; allowlist: string[] } | null> {
    const entry = this.chats.get(chatId);
    if (!entry) return null;
    this.chats.delete(chatId);
    await this.save();
    return entry;
  }

  /** Saved "Always allow" grants, per conversation (a Crew bot's conversation is the bot). */
  private always: ToolGrant[] = [];
  private grantsFile: string | undefined;
  private scope: "bot" | "conversation" = "conversation";
  private grantsSaving: Promise<void> = Promise.resolve();

  /** Keeps "Always allow" grants in `file` from now on, loading the saved ones. `scope` names what a grant covers in the UI. */
  async persistTo(file: string, scope: "bot" | "conversation"): Promise<void> {
    this.grantsFile = file;
    this.scope = scope;
    try {
      const saved = JSON.parse(await readFile(file, "utf8")) as { grants?: unknown };
      this.always = Array.isArray(saved.grants) ? saved.grants.filter(isGrant).slice(0, MAX_GRANTS) : [];
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw new Error("The saved tool permissions could not be read. Remove them in Settings and allow the tools again.");
    }
  }
  private saveGrants(): Promise<void> {
    const file = this.grantsFile;
    if (!file) return Promise.resolve();
    this.grantsSaving = this.grantsSaving.catch(() => {}).then(() => writeJson(file, { version: 1, grants: this.always }));
    return this.grantsSaving;
  }
  /** Saved "Always allow" grants, newest first, of one conversation or one connector when given. */
  savedGrants(filter: { conversationId?: string; provider?: string } = {}): ToolGrant[] {
    return this.always.filter(grant => (!filter.conversationId || grant.conversationId === filter.conversationId) && (!filter.provider || grant.provider === filter.provider))
      .sort((a, b) => b.createdAt - a.createdAt);
  }
  async removeGrant(id: unknown): Promise<void> {
    if (typeof id !== "string") throw new Error("Unknown permission.");
    const removed = this.always.find(grant => grant.id === id);
    if (!removed) throw new Error("This permission was already removed.");
    this.always = this.always.filter(grant => grant.id !== id);
    // The grant also allowed this session's calls: removing it asks again from the next call.
    this.grants.get(removed.conversationId)?.delete(JSON.stringify([removed.provider, removed.connectionId, removed.tool, removed.configHash]));
    await this.saveGrants();
    this.changed();
  }
  /**
   * D-014: copies one conversation's saved "Always allow" grants of a connector to another (one bot's
   * to another's), skipping ones the target already holds. Returns how many it added.
   */
  async copyGrants(from: string, to: string, provider: string): Promise<number> {
    const key = (grant: ToolGrant) => JSON.stringify([grant.provider, grant.connectionId, grant.tool, grant.configHash]);
    const held = new Set(this.always.filter(grant => grant.conversationId === to).map(key));
    const added = this.always.filter(grant => grant.conversationId === from && grant.provider === provider && !held.has(key(grant)))
      .map(grant => ({ ...grant, id: randomUUID(), conversationId: to, createdAt: Date.now() }));
    if (!added.length) return 0;
    this.always = [...added, ...this.always].slice(0, MAX_GRANTS);
    await this.saveGrants();
    this.changed();
    return added.length;
  }
  /** A deleted conversation's saved grants go with it. */
  async forget(conversationId: string): Promise<void> {
    const before = this.always.length;
    this.always = this.always.filter(grant => grant.conversationId !== conversationId);
    if (before !== this.always.length) await this.saveGrants();
  }
  private alwaysAllowed(conversationId: string, request: ScopedRequest): boolean {
    return !request.sensitive && Boolean(request.configHash) && this.always.some(grant => grant.conversationId === conversationId && grant.provider === request.provider
      && grant.connectionId === request.connectionId && grant.tool === request.tool && grant.configHash === request.configHash);
  }

  /** The first waiting request, of one conversation when given. */
  current(conversationId?: string): ToolApproval | null {
    for (const entry of this.pending.values()) if (conversationId === undefined || entry.review.conversationId === conversationId) return entry.review;
    return null;
  }
  /** Every waiting request, oldest first. Several conversations can each wait on their own. */
  list(): ToolApproval[] { return [...this.pending.values()].map(entry => entry.review); }

  /** A run ended (finished, stopped or lost): its "Allow for this request" grants end with it. */
  endRun(runId: string): void { this.turnGrants.delete(runId); }

  confirm(chat: Pick<Conversation, "id" | "title">, given: ScopedRequest, signal: AbortSignal, options: ConfirmOptions = {}): Promise<boolean> {
    const scoped = withFloor(given);
    const { connectionId, configHash, ...request } = scoped;
    const runId = options.runId ?? null;
    // The configuration (and, for connectors, the tool's own digest) is part of a chat grant too.
    const key = JSON.stringify([request.provider, connectionId, request.tool, configHash ?? null]);
    if (signal.aborted) return Promise.resolve(false);
    if (request.provider === "local" && NO_APPROVAL_TOOLS.includes(request.tool)) return Promise.resolve(true);
    // A sensitive call (it sends something out, or writes outside the chat's folder) is asked every time.
    const sensitive = Boolean(request.sensitive);
    if (this.allowed(chat.id, request)) return Promise.resolve(true);
    if (!sensitive && (this.grants.get(chat.id)?.has(key) || (runId !== null && this.turnGrants.get(runId)?.has(key)) || this.alwaysAllowed(chat.id, scoped))) return Promise.resolve(true);
    const level = (this.owner(chat.id) ?? this.chats.get(chat.id))?.level;
    // "Review for me": the review lets a routine call run; otherwise the card shows why it asked.
    if (level === "auto" && !sensitive && this.reviewer) {
      const reviewer = this.reviewer;
      return reviewer(request, signal).then((verdict) => verdict.allow && !signal.aborted ? true
        : this.ask(chat, scoped, request, key, runId, sensitive, signal, options, verdict.reason));
    }
    return this.ask(chat, scoped, request, key, runId, sensitive, signal, options);
  }

  private ask(chat: Pick<Conversation, "id" | "title">, scoped: ScopedRequest, request: ToolRequest, key: string, runId: string | null, sensitive: boolean,
    signal: AbortSignal, options: ConfirmOptions, autoReview?: string): Promise<boolean> {
    if (signal.aborted) return Promise.resolve(false);
    const { configHash } = scoped;
    const id = randomUUID();
    // The card shows the call scrubbed of credential-shaped text; the call itself runs as the bot wrote it.
    const review: ToolApproval = { ...request, arguments: scrubbedValue(request.arguments) as Record<string, unknown>, id, conversationId: chat.id, conversationTitle: chat.title,
      ...(configHash && this.grantsFile && !sensitive ? { alwaysAllow: this.scope } : {}), ...(autoReview ? { autoReview } : {}) };
    return new Promise(resolve => {
      let done = false;
      const finish = (approved: boolean, outcome: ApprovalOutcome | null) => {
        if (done) return;
        done = true;
        signal.removeEventListener("abort", cancel);
        this.pending.delete(id);
        const allowed = approved && !signal.aborted;
        try { if (outcome !== null) options.settled?.(signal.aborted && approved ? "cancelled" : outcome, review); } catch { /* A record that fails to save never blocks the call. */ }
        resolve(allowed);
      };
      const cancel = () => { finish(false, "cancelled"); this.changed(); };
      this.pending.set(id, { review, key, request: scoped, runId, finish });
      signal.addEventListener("abort", cancel, { once: true });
      this.changed();
    });
  }

  /** Reviews answered aloud on a call, so their settled line says so (taken once by `byVoice`). */
  private readonly spoken = new Set<string>();
  /** Whether this review was answered aloud on a call (asked once, when its record is written). */
  byVoice(id: string): boolean { return this.spoken.delete(id); }

  /** Decide a conversation's first waiting request; each conversation answers its own requests in order. `via` "voice": answered aloud on a call. */
  decide(id: string, decision: ToolDecision, via?: unknown): void {
    if (via === "voice") this.spoken.add(id);
    const target = [...this.pending.values()].find(entry => entry.review.id === id);
    const first = target && this.current(target.review.conversationId) === target.review ? target : undefined;
    if (!first) throw new Error("This review is no longer active.");
    // Crew's decisions log (Diagnostics); nothing is recorded in the classic app.
    recordDecision({ kind: "approval", outcome: decision });
    if (decision === "allow-once") {
      first.finish(true, "allow-once");
      this.changed();
      return;
    }
    if (decision === "allow-turn") {
      if (first.review.sensitive || sendsByName(first.review.tool)) throw new Error("This action is asked each time: allow it once or deny it.");
      if (first.runId === null) throw new Error("This tool can only be allowed once or for this chat.");
      const grants = this.turnGrants.get(first.runId) ?? new Set<string>();
      grants.add(first.key);
      this.turnGrants.set(first.runId, grants);
      for (const entry of this.pending.values()) {
        if (entry.runId === first.runId && entry.key === first.key && (entry === first || !entry.review.sensitive)) entry.finish(true, "allow-turn");
      }
      this.changed();
      return;
    }
    if (decision !== "allow-chat" && decision !== "allow-always" && decision !== "deny") throw new Error("Unknown tool approval decision.");
    if (first.review.sensitive && decision !== "deny") throw new Error("This action is asked each time: allow it once or deny it.");
    const approved = decision !== "deny";
    const chatId = first.review.conversationId;
    if (decision === "allow-always") {
      const { request } = first;
      if (!request.configHash || !request.connectionId || !this.grantsFile) throw new Error("This tool can only be allowed for this chat.");
      this.always = this.always.filter(grant => !(grant.conversationId === chatId && grant.provider === request.provider && grant.connectionId === request.connectionId && grant.tool === request.tool));
      this.always.push({ id: randomUUID(), conversationId: chatId, provider: request.provider, providerName: request.providerName ?? request.provider,
        account: request.account, connectionId: request.connectionId, tool: request.tool, configHash: request.configHash, createdAt: Date.now() });
      if (this.always.length > MAX_GRANTS) this.always.splice(0, this.always.length - MAX_GRANTS);
      void this.saveGrants().catch(() => {});
    }
    if (approved) {
      const grants = this.grants.get(chatId) ?? new Set<string>();
      grants.add(first.key);
      this.grants.set(chatId, grants);
    }
    // A chat grant or denial also resolves matching requests already waiting in this chat; a sensitive one waits for its own answer.
    for (const entry of this.pending.values()) {
      if (entry.review.conversationId === chatId && entry.key === first.key && (entry === first || !entry.review.sensitive)) entry.finish(approved, decision);
    }
    this.changed();
  }

  /** Withdraws waiting requests and forgets grants; with a chat id (the chat was deleted), also its level and allowlist. */
  clear(chatId?: string): void {
    if (chatId === undefined) { this.grants.clear(); this.turnGrants.clear(); }
    else {
      this.grants.delete(chatId);
      if (this.chats.delete(chatId)) void this.save().catch(() => {});
    }
    const before = this.pending.size;
    for (const entry of this.pending.values()) {
      if (chatId === undefined || entry.review.conversationId === chatId) entry.finish(false, "cancelled");
    }
    if (before !== this.pending.size) this.changed();
  }
}

function isGrant(value: unknown): value is ToolGrant {
  const grant = value as Partial<ToolGrant> | null;
  return Boolean(grant) && ["id", "conversationId", "provider", "providerName", "account", "connectionId", "tool", "configHash"].every(key => typeof (grant as Record<string, unknown>)[key] === "string")
    && typeof grant!.createdAt === "number";
}
