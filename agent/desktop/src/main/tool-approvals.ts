import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { mkdir } from "node:fs/promises";
import { dirname } from "node:path";
import { ALLOWLIST_LIMIT, APPROVAL_LEVELS, type ApprovalLevel, type ApprovalSettings } from "../crew-chat-cards-types.js";
import type { ConnectorId, Conversation, ToolApproval, ToolDecision, ToolRequest } from "../shared.js";
import { writeJson } from "./storage.js";

type ScopedRequest = ToolRequest & ({ provider: "local"; connectionId?: never } | { provider: ConnectorId; connectionId: string });
export type ConfirmTool = (request: ScopedRequest, signal: AbortSignal) => Promise<boolean>;

interface Pending {
  review: ToolApproval;
  key: string;
  finish(approved: boolean): void;
}

export interface ToolApprovalsOptions {
  /** Where each chat's approval level and command allowlist are kept; in memory only when absent. */
  file?: string;
}

/** Local tools that change files, which Auto-accept edits allows. */
export const EDIT_TOOLS: readonly string[] = ["write", "edit"];
/** The local tool that runs commands, which the allowlist applies to. */
export const COMMAND_TOOL = "bash";
// Anything that could chain, redirect or substitute a second command after an allowed prefix.
const COMMAND_CONTROL = /[;&|`$<>(){}\n\r\\]/;

/** Whether a command runs without asking under an allowlist: a prefix followed by nothing or a space, and no way to chain another command. */
export function allowlisted(command: unknown, allowlist: readonly string[]): boolean {
  if (typeof command !== "string") return false;
  const text = command.trim();
  if (!text || COMMAND_CONTROL.test(text)) return false;
  return allowlist.some((prefix) => text === prefix || text.startsWith(`${prefix} `));
}

/** Checked allowlist prefixes: trimmed, deduplicated, without characters a prefix cannot safely hold. */
export function checkedAllowlist(value: unknown): string[] {
  if (!Array.isArray(value)) throw new Error("The allowlist must be a list of commands.");
  const prefixes = [...new Set(value.map((entry) => typeof entry === "string" ? entry.trim().replace(/\s+/g, " ") : ""))].filter(Boolean);
  if (prefixes.length > ALLOWLIST_LIMIT) throw new Error(`Allow at most ${ALLOWLIST_LIMIT} commands.`);
  for (const prefix of prefixes) {
    if (prefix.length > 200 || COMMAND_CONTROL.test(prefix)) throw new Error(`"${prefix.slice(0, 40)}" cannot be allowed: use a plain command such as "npm test".`);
  }
  return prefixes;
}

interface SavedSettings { chats: Record<string, { level: ApprovalLevel; allowlist: string[] }>; fullAccessConfirmed: boolean }

/** Grants live in the desktop host. Only the trusted app window can approve the visible request. */
export class ToolApprovals {
  private grants = new Map<string, Set<string>>();
  private pending = new Map<string, Pending>();
  /** A host rule that approves some requests without asking (Crew's approval levels and command allowlist). */
  policy: ((conversationId: string, request: ToolRequest) => boolean) | null = null;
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

  /** A chat's approval level and allowlist ("Ask for approval" and none until changed). */
  settings(chatId: string): ApprovalSettings {
    const entry = this.chats.get(chatId);
    return { level: entry?.level ?? "ask", allowlist: [...entry?.allowlist ?? []], fullAccessConfirmed: this.fullAccessConfirmed };
  }

  /** Sets a chat's level. Full access needs `confirmed` until the user has confirmed it once. Waiting requests the new level allows run. */
  async setLevel(chatId: string, level: ApprovalLevel, confirmed = false): Promise<ApprovalSettings> {
    if (!APPROVAL_LEVELS.includes(level)) throw new Error("Unknown approval level.");
    if (level === "full" && !this.fullAccessConfirmed) {
      if (!confirmed) throw new Error("Confirm Full access before turning it on.");
      this.fullAccessConfirmed = true;
    }
    this.chats.set(chatId, { level, allowlist: this.chats.get(chatId)?.allowlist ?? [] });
    this.release(chatId);
    await this.save();
    return this.settings(chatId);
  }

  /** Replaces a chat's command allowlist. */
  async setAllowlist(chatId: string, prefixes: unknown): Promise<ApprovalSettings> {
    const allowlist = checkedAllowlist(prefixes);
    this.chats.set(chatId, { level: this.chats.get(chatId)?.level ?? "ask", allowlist });
    this.release(chatId);
    await this.save();
    return this.settings(chatId);
  }

  /** Whether a chat's level or allowlist lets a request run without asking. */
  private allowed(chatId: string, request: ToolRequest): boolean {
    const entry = this.chats.get(chatId);
    if (!entry) return false;
    if (entry.level === "full") return true;
    if (request.provider !== "local") return false;
    if (entry.level === "edits" && EDIT_TOOLS.includes(request.tool)) return true;
    return request.tool === COMMAND_TOOL && allowlisted(request.arguments.command, entry.allowlist);
  }

  /** Runs the waiting requests of a chat that its settings now allow. */
  private release(chatId: string): void {
    let released = false;
    for (const entry of this.pending.values()) {
      if (entry.review.conversationId === chatId && this.allowed(chatId, entry.review)) { entry.finish(true); released = true; }
    }
    if (released) this.changed();
  }
  /** The first waiting request, of one conversation when given. */
  current(conversationId?: string): ToolApproval | null {
    for (const entry of this.pending.values()) if (conversationId === undefined || entry.review.conversationId === conversationId) return entry.review;
    return null;
  }
  /** Every waiting request, oldest first. Several conversations can each wait on their own. */
  list(): ToolApproval[] { return [...this.pending.values()].map(entry => entry.review); }

  confirm(chat: Pick<Conversation, "id" | "title">, { connectionId, ...request }: ScopedRequest, signal: AbortSignal): Promise<boolean> {
    const key = JSON.stringify([request.provider, connectionId, request.tool]);
    if (signal.aborted) return Promise.resolve(false);
    if (this.grants.get(chat.id)?.has(key) || this.allowed(chat.id, request)) return Promise.resolve(true);
    if (this.policy?.(chat.id, request)) return Promise.resolve(true);
    const id = randomUUID();
    const review: ToolApproval = { ...request, id, conversationId: chat.id, conversationTitle: chat.title };
    return new Promise(resolve => {
      const finish = (approved: boolean) => {
        signal.removeEventListener("abort", cancel);
        this.pending.delete(id);
        resolve(approved && !signal.aborted);
      };
      const cancel = () => { finish(false); this.changed(); };
      this.pending.set(id, { review, key, finish });
      signal.addEventListener("abort", cancel, { once: true });
      this.changed();
    });
  }

  /** Decide a conversation's first waiting request; each conversation answers its own requests in order. */
  decide(id: string, decision: ToolDecision): void {
    const target = [...this.pending.values()].find(entry => entry.review.id === id);
    const first = target && this.current(target.review.conversationId) === target.review ? target : undefined;
    if (!first) throw new Error("This review is no longer active.");
    if (decision === "allow-once") {
      first.finish(true);
      this.changed();
      return;
    }
    if (decision !== "allow-chat" && decision !== "deny") throw new Error("Unknown tool approval decision.");
    const approved = decision === "allow-chat";
    const chatId = first.review.conversationId;
    if (approved) {
      const grants = this.grants.get(chatId) ?? new Set<string>();
      grants.add(first.key);
      this.grants.set(chatId, grants);
    }
    // A chat grant or denial also resolves matching requests already waiting in this chat.
    for (const entry of this.pending.values()) {
      if (entry.review.conversationId === chatId && entry.key === first.key) entry.finish(approved);
    }
    this.changed();
  }

  /** Withdraws waiting requests and forgets grants; with a chat id (the chat was deleted), also its level and allowlist. */
  clear(chatId?: string): void {
    if (chatId === undefined) this.grants.clear();
    else {
      this.grants.delete(chatId);
      if (this.chats.delete(chatId)) void this.save().catch(() => {});
    }
    const before = this.pending.size;
    for (const entry of this.pending.values()) {
      if (chatId === undefined || entry.review.conversationId === chatId) entry.finish(false);
    }
    if (before !== this.pending.size) this.changed();
  }
}
