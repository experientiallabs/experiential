import { randomUUID } from "node:crypto";
import type { ConnectorId, Conversation, ToolApproval, ToolDecision, ToolRequest } from "../shared.js";

type ScopedRequest = ToolRequest & ({ provider: "local"; connectionId?: never } | { provider: ConnectorId; connectionId: string });
export type ConfirmTool = (request: ScopedRequest, signal: AbortSignal) => Promise<boolean>;

interface Pending {
  review: ToolApproval;
  key: string;
  finish(approved: boolean): void;
}

/** Grants live in the desktop host. Only the trusted app window can approve the visible request. */
export class ToolApprovals {
  private grants = new Map<string, Set<string>>();
  private pending = new Map<string, Pending>();
  constructor(private changed: () => void) {}
  current(): ToolApproval | null { return this.pending.values().next().value?.review ?? null; }

  confirm(chat: Pick<Conversation, "id" | "title">, { connectionId, ...request }: ScopedRequest, signal: AbortSignal): Promise<boolean> {
    const key = JSON.stringify([request.provider, connectionId, request.tool]);
    if (signal.aborted) return Promise.resolve(false);
    if (this.grants.get(chat.id)?.has(key)) return Promise.resolve(true);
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
      if (this.pending.size === 1) this.changed();
    });
  }

  decide(id: string, decision: ToolDecision): void {
    const first = this.pending.values().next().value;
    if (!first || first.review.id !== id) throw new Error("This review is no longer active.");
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

  clear(chatId?: string): void {
    if (chatId === undefined) this.grants.clear();
    else this.grants.delete(chatId);
    const visible = this.current();
    for (const entry of this.pending.values()) {
      if (chatId === undefined || entry.review.conversationId === chatId) entry.finish(false);
    }
    if (visible !== this.current()) this.changed();
  }
}
