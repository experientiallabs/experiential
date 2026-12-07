import { randomUUID } from "node:crypto";
import type { ConnectorApproval } from "../shared.js";
import type { ConfirmWrite } from "./connector-tools.js";

/** Only the trusted app window can resolve a review. The exact arguments stay held by the host. */
export class ConnectorApprovals {
  private queue = new Map<string, { review: ConnectorApproval; finish: (approved: boolean) => void }>();
  constructor(private changed: () => void) {}
  current(): ConnectorApproval | null { return this.queue.values().next().value?.review ?? null; }
  confirm: ConfirmWrite = async (provider, account, tool, args, signal) => {
    if (signal.aborted) return false;
    const id = randomUUID();
    const review: ConnectorApproval = { id, provider, account, tool, arguments: args };
    return new Promise(resolve => {
      const cancelled = () => finish(false);
      const finish = (approved: boolean) => {
        signal.removeEventListener("abort", cancelled);
        this.queue.delete(id);
        resolve(approved && !signal.aborted);
        this.changed();
      };
      this.queue.set(id, { review, finish });
      signal.addEventListener("abort", cancelled, { once: true });
      this.changed();
    });
  };
  decide(id: string, approved: boolean) {
    if (this.current()?.id !== id || typeof approved !== "boolean") throw new Error("This review is no longer active.");
    this.queue.get(id)?.finish(approved);
  }
}
