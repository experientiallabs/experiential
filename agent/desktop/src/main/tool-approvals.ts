import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import type { ConnectorId, Conversation, ToolApproval, ToolDecision, ToolGrant, ToolRequest } from "../shared.js";
import { writeJson } from "./storage.js";

/** `configHash` is the connector account's configuration: an "always" grant holds only while it is unchanged. */
type ScopedRequest = ToolRequest & ({ provider: "local"; connectionId?: never; configHash?: never } | { provider: ConnectorId; connectionId: string; configHash?: string });
export type ConfirmTool = (request: ScopedRequest, signal: AbortSignal) => Promise<boolean>;

interface Pending {
  review: ToolApproval;
  key: string;
  request: ScopedRequest;
  finish(approved: boolean): void;
}
const MAX_GRANTS = 2_000;

/** Grants live in the desktop host. Only the trusted app window can approve the visible request. */
export class ToolApprovals {
  private grants = new Map<string, Set<string>>();
  private pending = new Map<string, Pending>();
  /** Saved "Always allow" grants, per conversation (a Crew bot's conversation is the bot). */
  private always: ToolGrant[] = [];
  private file: string | undefined;
  private scope: "bot" | "conversation" = "conversation";
  private saving: Promise<void> = Promise.resolve();
  constructor(private changed: () => void) {}

  /** Keeps "Always allow" grants in `file` from now on, loading the saved ones. `scope` names what a grant covers in the UI. */
  async persistTo(file: string, scope: "bot" | "conversation"): Promise<void> {
    this.file = file;
    this.scope = scope;
    try {
      const saved = JSON.parse(await readFile(file, "utf8")) as { grants?: unknown };
      this.always = Array.isArray(saved.grants) ? saved.grants.filter(isGrant).slice(0, MAX_GRANTS) : [];
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw new Error("The saved tool permissions could not be read. Remove them in Settings and allow the tools again.");
    }
  }
  private save(): Promise<void> {
    const file = this.file;
    if (!file) return Promise.resolve();
    this.saving = this.saving.catch(() => {}).then(() => writeJson(file, { version: 1, grants: this.always }));
    return this.saving;
  }
  /** Saved "Always allow" grants, newest first, of one conversation or one connector when given. */
  savedGrants(filter: { conversationId?: string; provider?: string } = {}): ToolGrant[] {
    return this.always.filter(grant => (!filter.conversationId || grant.conversationId === filter.conversationId) && (!filter.provider || grant.provider === filter.provider))
      .sort((a, b) => b.createdAt - a.createdAt);
  }
  async removeGrant(id: unknown): Promise<void> {
    if (typeof id !== "string") throw new Error("Unknown permission.");
    const before = this.always.length;
    this.always = this.always.filter(grant => grant.id !== id);
    if (before === this.always.length) throw new Error("This permission was already removed.");
    await this.save();
    this.changed();
  }
  /** A deleted conversation's saved grants go with it. */
  async forget(conversationId: string): Promise<void> {
    const before = this.always.length;
    this.always = this.always.filter(grant => grant.conversationId !== conversationId);
    if (before !== this.always.length) await this.save();
  }
  private alwaysAllowed(conversationId: string, request: ScopedRequest): boolean {
    return Boolean(request.configHash) && this.always.some(grant => grant.conversationId === conversationId && grant.provider === request.provider
      && grant.tool === request.tool && grant.configHash === request.configHash);
  }

  /** The first waiting request, of one conversation when given. */
  current(conversationId?: string): ToolApproval | null {
    for (const entry of this.pending.values()) if (conversationId === undefined || entry.review.conversationId === conversationId) return entry.review;
    return null;
  }
  /** Every waiting request, oldest first. Several conversations can each wait on their own. */
  list(): ToolApproval[] { return [...this.pending.values()].map(entry => entry.review); }

  confirm(chat: Pick<Conversation, "id" | "title">, scoped: ScopedRequest, signal: AbortSignal): Promise<boolean> {
    const { connectionId, configHash, ...request } = scoped;
    const key = JSON.stringify([request.provider, connectionId, request.tool]);
    if (signal.aborted) return Promise.resolve(false);
    if (this.grants.get(chat.id)?.has(key) || this.alwaysAllowed(chat.id, scoped)) return Promise.resolve(true);
    const id = randomUUID();
    const review: ToolApproval = { ...request, id, conversationId: chat.id, conversationTitle: chat.title, ...(configHash && this.file ? { alwaysAllow: this.scope } : {}) };
    return new Promise(resolve => {
      const finish = (approved: boolean) => {
        signal.removeEventListener("abort", cancel);
        this.pending.delete(id);
        resolve(approved && !signal.aborted);
      };
      const cancel = () => { finish(false); this.changed(); };
      this.pending.set(id, { review, key, request: scoped, finish });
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
    if (decision !== "allow-chat" && decision !== "allow-always" && decision !== "deny") throw new Error("Unknown tool approval decision.");
    const approved = decision !== "deny";
    const chatId = first.review.conversationId;
    if (decision === "allow-always") {
      const { request } = first;
      if (!request.configHash || !this.file) throw new Error("This tool can only be allowed for this chat.");
      this.always = this.always.filter(grant => !(grant.conversationId === chatId && grant.provider === request.provider && grant.tool === request.tool));
      this.always.push({ id: randomUUID(), conversationId: chatId, provider: request.provider, providerName: request.providerName ?? request.provider,
        account: request.account, tool: request.tool, configHash: request.configHash, createdAt: Date.now() });
      if (this.always.length > MAX_GRANTS) this.always.splice(0, this.always.length - MAX_GRANTS);
      void this.save().catch(() => {});
    }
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

  clear(chatId?: string): void {
    if (chatId === undefined) this.grants.clear();
    else this.grants.delete(chatId);
    const before = this.pending.size;
    for (const entry of this.pending.values()) {
      if (chatId === undefined || entry.review.conversationId === chatId) entry.finish(false);
    }
    if (before !== this.pending.size) this.changed();
  }
}

function isGrant(value: unknown): value is ToolGrant {
  const grant = value as Partial<ToolGrant> | null;
  return Boolean(grant) && ["id", "conversationId", "provider", "providerName", "account", "tool", "configHash"].every(key => typeof (grant as Record<string, unknown>)[key] === "string")
    && typeof grant!.createdAt === "number";
}
