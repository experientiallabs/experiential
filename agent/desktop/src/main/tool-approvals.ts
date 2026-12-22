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

/**
 * Local tools that touch nothing outside the conversation: asking the person a question and keeping the
 * agent's own plan. They never ask for approval (a gate on them only trains people to click Allow
 * without reading).
 */
export const NO_APPROVAL_TOOLS: readonly string[] = ["ask_user", "todo_write"];
/** Grants live in the desktop host. Only the trusted app window can approve the visible request. */
export class ToolApprovals {
  private grants = new Map<string, Set<string>>();
  private pending = new Map<string, Pending>();
  constructor(private changed: () => void) {}

  /** Saved "Always allow" grants, per conversation. */
  private always: ToolGrant[] = [];
  private grantsFile: string | undefined;
  private grantsSaving: Promise<void> = Promise.resolve();

  /** Keeps "Always allow" grants in `file` from now on, loading the saved ones. */
  async persistTo(file: string): Promise<void> {
    this.grantsFile = file;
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

  confirm(chat: Pick<Conversation, "id" | "title">, scoped: ScopedRequest, signal: AbortSignal): Promise<boolean> {
    const { connectionId, configHash, ...request } = scoped;
    // The configuration (and, for connectors, the tool's own digest) is part of a chat grant too.
    const key = JSON.stringify([request.provider, connectionId, request.tool, configHash ?? null]);
    if (signal.aborted) return Promise.resolve(false);
    if (request.provider === "local" && NO_APPROVAL_TOOLS.includes(request.tool)) return Promise.resolve(true);
    // A sensitive call (it sends something out, or writes outside the chat's folder) is asked every time.
    const sensitive = Boolean(request.sensitive);
    if (!sensitive && (this.grants.get(chat.id)?.has(key) || this.alwaysAllowed(chat.id, scoped))) return Promise.resolve(true);
    const id = randomUUID();
    const review: ToolApproval = { ...request, id, conversationId: chat.id, conversationTitle: chat.title, ...(configHash && this.grantsFile && !sensitive ? { alwaysAllow: true } : {}) };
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
      if (entry.review.conversationId === chatId && entry.key === first.key && (entry === first || !entry.review.sensitive)) entry.finish(approved);
    }
    this.changed();
  }

  /** Withdraws waiting requests and forgets this session's chat grants, of one chat when given. */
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
  return Boolean(grant) && ["id", "conversationId", "provider", "providerName", "account", "connectionId", "tool", "configHash"].every(key => typeof (grant as Record<string, unknown>)[key] === "string")
    && typeof grant!.createdAt === "number";
}
