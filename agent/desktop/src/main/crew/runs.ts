import type { RunEndStatus } from "../../../../src/runner/protocol.js";
import type { CrewAppServices } from "../crew-features/services.js";
import { summarizeTurn, type TurnSummary } from "./transcript.js";

/** How a wait ended. `needs_input`: a tool request or a question waits for the user. */
export type WaitStatus = RunEndStatus | "needs_input" | "timeout";
export interface WaitOutcome {
  status: WaitStatus;
  runId: string;
  turn: TurnSummary | null;
  /** The tool request that waits for the user, when `status` is `needs_input` because of one. */
  approval?: { tool: string; provider: string };
}

const REMEMBERED_ENDINGS = 500;
const APPROVAL_POLL_MS = 250;

/** Waits for runs to end, for the CLI and the MCP server. One listener for the app's lifetime. */
export class RunWatcher {
  private readonly endings = new Map<string, RunEndStatus>();
  private readonly waiters = new Map<string, Set<() => void>>();
  constructor(private readonly app: CrewAppServices) {
    app.listen({ ended: (run) => {
      this.endings.set(run.runId, run.status);
      if (this.endings.size > REMEMBERED_ENDINGS) this.endings.delete(this.endings.keys().next().value!);
      for (const wake of this.waiters.get(run.runId) ?? []) wake();
      this.waiters.delete(run.runId);
    } });
  }

  private running(conversationId: string, runId: string): boolean {
    return !this.endings.has(runId) && this.app.activeRuns().some((run) => run.conversationId === conversationId && run.runId === runId);
  }

  /** The run's summary as saved, once it ended. */
  async summary(conversationId: string, runId: string): Promise<TurnSummary | null> {
    const turn = (await this.app.history(conversationId)).find((entry) => entry.id === runId);
    return turn ? summarizeTurn(turn) : null;
  }

  /**
   * Waits until the run ends, the time runs out, the signal aborts, or (with `stopOnInput`) a tool
   * request of this conversation waits for the user.
   */
  async wait(conversationId: string, runId: string, options: { timeoutMs: number; stopOnInput: boolean; signal?: AbortSignal }): Promise<WaitOutcome> {
    let wake!: () => void;
    const ended = new Promise<void>((resolve) => { wake = resolve; });
    const set = this.waiters.get(runId) ?? new Set();
    set.add(wake);
    this.waiters.set(runId, set);
    let timer: ReturnType<typeof setTimeout> | undefined;
    let poll: ReturnType<typeof setInterval> | undefined;
    try {
      if (this.running(conversationId, runId)) {
        const outcome = await new Promise<"ended" | "timeout" | "input" | "aborted">((resolve) => {
          void ended.then(() => resolve("ended"));
          timer = setTimeout(() => resolve("timeout"), options.timeoutMs);
          options.signal?.addEventListener("abort", () => resolve("aborted"), { once: true });
          const check = () => {
            if (!this.running(conversationId, runId)) resolve("ended");
            else if (options.stopOnInput && this.app.approvals(conversationId).length) resolve("input");
          };
          poll = setInterval(check, APPROVAL_POLL_MS);
          check();
        });
        if (outcome === "aborted") throw new Error("The client went away.");
        if (outcome === "timeout") return { status: "timeout", runId, turn: await this.summary(conversationId, runId) };
        if (outcome === "input") {
          const request = this.app.approvals(conversationId)[0];
          return { status: "needs_input", runId, turn: await this.summary(conversationId, runId), ...(request ? { approval: { tool: request.tool, provider: request.providerName ?? request.provider } } : {}) };
        }
      }
      const turn = await this.summary(conversationId, runId);
      const status = turn && turn.status !== "running" ? turn.status : this.endings.get(runId) ?? "interrupted";
      return { status: turn?.question && status === "complete" ? "needs_input" : status, runId, turn };
    } finally {
      clearTimeout(timer);
      clearInterval(poll);
      set.delete(wake);
      if (!set.size) this.waiters.delete(runId);
    }
  }
}
