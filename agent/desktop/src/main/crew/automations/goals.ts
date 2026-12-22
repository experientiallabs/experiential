import { randomUUID } from "node:crypto";
import type { CrewChat, CrewRoster } from "../../../shared.js";
import { conversationOf, type AutomationEngine, type RunOutcome } from "./engine.js";
import { checkedBudget, type AutomationStore } from "./store.js";
import { DEFAULT_GOAL_BUDGET, type GoalBudget, type GoalRun } from "./types.js";

const summary = (text: string) => text.replace(/\s+/g, " ").trim().slice(0, 400);

/**
 * Goals ("work until done"): one chat works turn after turn toward a goal. Each turn is a watched
 * run; the loop ends when the bot calls `goal_done`, the user stops it, a turn fails, or the turn,
 * credit or time budget runs out.
 */
export class GoalManager {
  /** Summaries from `goal_done`, applied when the turn that called it ends. */
  private readonly finishing = new Map<string, string>();
  /** The automation run each automation-started goal reports back to. */
  private readonly automationRuns = new Map<string, string>();

  constructor(private readonly store: AutomationStore, private readonly engine: AutomationEngine, private readonly host: {
    now(): number; roster(): CrewRoster; changed(): void; stop(conversationId: string): Promise<void>; notify?(title: string, body: string, chat: CrewChat, kind?: "done" | "needs-you" | "failed"): void;
  }) {}

  /**
   * Goals the last session left working: once the engine runs, each one within its budget picks up
   * where it was with a new turn (GP-58); one past its turns, credits or minutes ends as cut off.
   */
  async recover(): Promise<void> {
    let changed = false;
    for (const goal of this.store.goals) {
      if (goal.status !== "working") continue;
      const { maxTurns, maxCredits, maxMinutes } = goal.budget;
      const spent = goal.turns >= maxTurns || goal.credits >= maxCredits || (this.host.now() - goal.startedAt) / 60_000 >= maxMinutes;
      if (spent) { goal.status = "failed"; goal.endedAt = this.host.now(); goal.detail = "The app closed while it worked."; changed = true; continue; }
      this.resuming.add(goal.id);
    }
    if (changed) await this.store.saveGoals();
  }
  /** Starts the turns `recover` kept for after the engine started. */
  async resume(): Promise<void> {
    for (const id of [...this.resuming]) {
      this.resuming.delete(id);
      const goal = this.store.goals.find((entry) => entry.id === id);
      if (goal?.status === "working") await this.turn(goal, `The app restarted while you worked toward this goal. Pick it up where you were. The goal: ${goal.goal}`);
    }
    this.host.changed();
  }
  private readonly resuming = new Set<string>();

  working(conversationId: string): GoalRun | undefined {
    return this.store.goals.find((goal) => goal.status === "working" && goal.conversationId === conversationId);
  }

  workingFor(match: (chat: CrewChat) => boolean): GoalRun[] {
    return this.store.goals.filter((goal) => goal.status === "working" && match(goal.chat));
  }

  async start(chat: CrewChat, text: unknown, budget: Partial<GoalBudget> | undefined, from?: { automationId: string; runId: string; prompt: string }): Promise<GoalRun> {
    if (typeof text !== "string" || !text.trim()) throw new Error("Write the goal.");
    if (text.length > 8000) throw new Error("The goal is longer than 8000 characters.");
    const conversationId = conversationOf(this.host.roster(), chat);
    if (!conversationId) throw new Error("That bot or channel no longer exists.");
    if (this.working(conversationId)) throw new Error("This chat is already working on a goal. Stop it first.");
    const goal: GoalRun = {
      id: randomUUID(), chat: { kind: chat.kind, id: chat.id }, conversationId, goal: text.trim(), status: "working",
      budget: checkedBudget(budget, DEFAULT_GOAL_BUDGET), turns: 0, credits: 0, startedAt: this.host.now(), runIds: [],
      ...(from ? { automationId: from.automationId } : {}),
    };
    if (from) this.automationRuns.set(goal.id, from.runId);
    this.store.goals.push(goal);
    await this.store.saveGoals();
    await this.turn(goal, from?.prompt);
    this.host.changed();
    return goal;
  }

  private prompt(goal: GoalRun, opening?: string): string {
    const { maxTurns, maxCredits, maxMinutes } = goal.budget;
    if (goal.turns === 0) {
      return [opening ?? `Goal: ${goal.goal}`, "",
        `Work toward this goal on your own until it is done. You have ${maxTurns} turns, ${maxCredits} credits and ${maxMinutes} minutes in all.`,
        "End each turn by calling goal_progress with one line on where you are. When the goal is fully done, call goal_done with a short summary. If you are blocked on something only the user can decide, call goal_done and say what is needed."].join("\n");
    }
    const minutes = Math.round((this.host.now() - goal.startedAt) / 60_000);
    return [opening ?? `Keep working toward the goal: ${goal.goal}`, "",
      `Turn ${goal.turns + 1} of ${maxTurns}; ${Math.round(goal.credits)} of ${maxCredits} credits and ${minutes} of ${maxMinutes} minutes used.`,
      goal.progress ? `Where you were: ${goal.progress}` : "", "Call goal_done when it is done."].filter(Boolean).join("\n");
  }

  private async turn(goal: GoalRun, opening?: string): Promise<void> {
    const elapsed = (this.host.now() - goal.startedAt) / 60_000;
    const run = await this.engine.enqueue({
      id: goal.id, name: `Goal: ${goal.goal.slice(0, 60)}`, chat: goal.chat, cause: "goal", dueAt: this.host.now(), prompt: this.prompt(goal, opening),
      budget: { maxCredits: Math.max(0, goal.budget.maxCredits - goal.credits), maxMinutes: Math.max(1, goal.budget.maxMinutes - elapsed) },
      onEnd: (outcome) => void this.after(goal.id, outcome).catch(() => {}),
    });
    if (!run) await this.finish(goal, "failed", "Its bot or channel no longer exists.");
  }

  /** Records `goal_done`: the goal finishes when the current turn ends. */
  done(conversationId: string, text: unknown): GoalRun {
    const goal = this.working(conversationId);
    if (!goal) throw new Error("This chat is not working on a goal.");
    this.finishing.set(goal.id, summary(String(text ?? "")) || "Done.");
    return goal;
  }
  async progress(conversationId: string, note: unknown): Promise<GoalRun> {
    const goal = this.working(conversationId);
    if (!goal) throw new Error("This chat is not working on a goal.");
    goal.progress = summary(String(note ?? ""));
    await this.store.saveGoals();
    this.host.changed();
    return goal;
  }

  private async after(id: string, outcome: RunOutcome): Promise<void> {
    const goal = this.store.goals.find((entry) => entry.id === id);
    if (!goal) return;
    goal.turns += outcome.status === "stopped" && !outcome.run.startedAt ? 0 : 1;
    goal.credits = Math.round((goal.credits + outcome.credits) * 100) / 100;
    if (outcome.runId) goal.runIds.push(outcome.runId);
    if (goal.status !== "working") { await this.store.saveGoals(); this.host.changed(); return; }
    const finished = this.finishing.get(goal.id);
    const { maxTurns, maxCredits, maxMinutes } = goal.budget;
    const minutes = (this.host.now() - goal.startedAt) / 60_000;
    if (finished !== undefined) { this.finishing.delete(goal.id); goal.progress = finished; return this.finish(goal, "done"); }
    switch (outcome.status) {
      case "stopped": return this.finish(goal, "stopped", "Stopped.");
      case "failed": return this.finish(goal, "failed", outcome.run.detail ?? "A turn failed.");
      case "limit": return this.finish(goal, "limit", outcome.run.detail ?? "A turn reached its limit.");
      default: break;
    }
    if (goal.turns >= maxTurns) return this.finish(goal, "limit", `Used all ${maxTurns} turns before it was done.`);
    if (goal.credits >= maxCredits) return this.finish(goal, "limit", `Used its ${maxCredits} credits before it was done.`);
    if (minutes >= maxMinutes) return this.finish(goal, "limit", `Used its ${maxMinutes} minutes before it was done.`);
    await this.store.saveGoals();
    await this.turn(goal);
    this.host.changed();
  }

  private async finish(goal: GoalRun, status: GoalRun["status"], detail?: string): Promise<void> {
    goal.status = status;
    goal.endedAt = this.host.now();
    if (detail) goal.detail = detail;
    await this.store.saveGoals();
    const runId = this.automationRuns.get(goal.id);
    const run = runId ? this.store.runs.find((entry) => entry.id === runId) : undefined;
    if (run) {
      this.automationRuns.delete(goal.id);
      run.status = status === "done" ? "done" : status === "limit" ? "limit" : status === "stopped" ? "stopped" : "failed";
      run.endedAt = goal.endedAt; run.credits = goal.credits;
      run.detail = status === "done" ? `Goal done in ${goal.turns} turns.` : detail ?? status;
      if (goal.progress) run.summary = goal.progress;
      await this.store.saveRuns();
    }
    this.host.notify?.(status === "done" ? "Goal done" : "Goal ended", status === "done" ? goal.progress ?? goal.goal : detail ?? "", goal.chat, status === "done" ? "done" : "failed");
    this.host.changed();
  }

  /** Hides a goal's card in the chat's Goals panel (or shows it again); a working goal stays working. */
  async dismiss(id: unknown, dismissed: boolean): Promise<void> {
    const goal = this.store.goals.find((entry) => entry.id === id);
    if (!goal) throw new Error("This goal is gone.");
    if (dismissed) goal.dismissed = true; else delete goal.dismissed;
    await this.store.saveGoals();
    this.host.changed();
  }

  async stop(id: unknown): Promise<void> {
    const goal = this.store.goals.find((entry) => entry.id === id);
    if (!goal || goal.status !== "working") throw new Error("This goal is not working.");
    await this.finish(goal, "stopped", "Stopped by you.");
    await this.engine.dropPending(goal.id, "The goal was stopped.");
    if (this.engine.causeOf(goal.conversationId) === "goal") await this.host.stop(goal.conversationId);
  }
}
