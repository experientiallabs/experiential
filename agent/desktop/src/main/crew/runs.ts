import type { RunEndStatus } from "../../../../src/runner/protocol.js";
import type { Turn } from "../../shared.js";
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
  /** The teammates the run handed work to (its job tree), and how each part went. */
  parts?: JobPart[];
}
/** One hand-off of a run to a teammate (a subagent call). Teammates run inside the lead's run and stop with it. */
export interface JobPart { agent: string; status: "running" | "complete" | "failed" }

/** The hand-offs in a turn's events, in call order. */
export function jobParts(turn: Turn): JobPart[] {
  const parts = new Map<string, JobPart>();
  for (const event of turn.events) {
    if (event.type === "tool_start" && event.name === "subagent") {
      const agent = typeof event.args.agent === "string" && event.args.agent ? event.args.agent : "teammate";
      parts.set(event.id, { agent, status: "running" });
    } else if (event.type === "tool_end" && parts.has(event.id)) parts.get(event.id)!.status = event.isError ? "failed" : "complete";
  }
  return [...parts.values()];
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
    return (await this.read(conversationId, runId)).turn;
  }
  private async read(conversationId: string, runId: string): Promise<{ turn: TurnSummary | null; parts?: JobPart[] }> {
    const turn = (await this.app.history(conversationId)).find((entry) => entry.id === runId);
    if (!turn) return { turn: null };
    const parts = jobParts(turn);
    return { turn: summarizeTurn(turn), ...(parts.length ? { parts } : {}) };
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
        if (outcome === "timeout") return { status: "timeout", runId, ...await this.read(conversationId, runId) };
        if (outcome === "input") {
          const request = this.app.approvals(conversationId)[0];
          return { status: "needs_input", runId, ...await this.read(conversationId, runId), ...(request ? { approval: { tool: request.tool, provider: request.providerName ?? request.provider } } : {}) };
        }
      }
      const read = await this.read(conversationId, runId);
      const turn = read.turn;
      const status = turn && turn.status !== "running" ? turn.status : this.endings.get(runId) ?? "interrupted";
      return { status: turn?.question && status === "complete" ? "needs_input" : status, runId, ...read };
    } finally {
      clearTimeout(timer);
      clearInterval(poll);
      set.delete(wake);
      if (!set.size) this.waiters.delete(runId);
    }
  }
}
