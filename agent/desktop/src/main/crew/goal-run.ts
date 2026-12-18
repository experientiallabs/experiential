import { randomUUID } from "node:crypto";
import { crewAgentName, type CrewChannel } from "../../shared.js";
import { parseMentions } from "../../crew-mentions.js";
import { MAX_GOAL_TURNS, type GoalRun, type GoalStatus } from "../../crew-rooms.js";
import { coordinatorInstructions, goalDecision, visibleText, workerInstructions } from "./room-prompts.js";
import type { Room, RoomEngine, TurnResult } from "./rooms.js";

const MAX_MISSES = 3;
const MAX_REPEATS = 3;

/**
 * "Finish together": the coordinator (the first member the goal @mentions, else the lead) hands one
 * step at a time to a member until it declares the goal completed, needs the user, or is blocked.
 * At most 13 turns; mentions are never followed in goal turns.
 */
export async function runGoal(engine: RoomEngine, room: Room, channel: CrewChannel, goal: string, launched: () => void): Promise<void> {
  const members = engine.members(channel);
  const named = parseMentions(goal, await engine.targets(channel)).botIds;
  const coordinator = members.find((bot) => bot.id === named[0]) ?? members.find((bot) => bot.id === channel.leadId)!;
  const now = () => engine.host.now?.() ?? Date.now();
  if (!goal) { engine.row(room, "goal", "Describe the goal after /goal to start a run."); return; }
  const run: GoalRun = { id: randomUUID(), goal, coordinatorId: coordinator.id, status: "working", turn: 0, max: MAX_GOAL_TURNS, startedAt: now() };
  room.log.goals = [...room.log.goals.slice(-49), run];
  const generation = room.generation;
  const end = (status: GoalStatus, detail: string, row: string) => {
    Object.assign(run, { status, detail, endedAt: now() });
    engine.row(room, "goal", row, coordinator.id);
  };
  /** A step that failed (not stopped) is retried once. */
  const attempt = async (step: () => Promise<TurnResult>): Promise<TurnResult> => {
    const first = await step();
    return first.status === "error" || first.status === "interrupted" ? step() : first;
  };
  let misses = 0, note: string | undefined;
  const repeats = new Map<string, number>();
  let lastResult = "";
  while (run.turn < MAX_GOAL_TURNS) {
    if (generation !== room.generation) { if (run.status === "working") end("stopped", "", "Goal run stopped."); return; }
    run.turn += 1;
    const turn = run.turn, firstTurn = turn === 1;
    const result = await attempt(() => engine.member(room, channel, {
      botId: coordinator.id, origin: firstTurn ? "user" : "goal", goalId: run.id,
      prompt: firstTurn ? goal : `Turn ${turn} of ${MAX_GOAL_TURNS}. ${lastResult ? `The last step's result is above.` : ""} Decide the next step or finish.`,
      instructions: (context) => coordinatorInstructions(channel, coordinator, members, goal, turn, MAX_GOAL_TURNS, context, note),
      launched,
    }));
    if (result.status === "aborted") { end("stopped", "", "Goal run stopped."); return; }
    if (result.status !== "complete") { end("failed", visibleText(result.text), `Goal run failed: ${coordinator.name}'s turn did not finish.`); return; }
    const decision = goalDecision(result.text);
    if (!decision) {
      misses += 1;
      if (misses >= MAX_MISSES) { end("blocked", "No decision", `Goal blocked: ${coordinator.name} gave no decision three times.`); return; }
      note = "Your last reply had no valid control block. End this reply with exactly one.";
      continue;
    }
    note = undefined;
    if (decision.status !== "continue") {
      const words = { completed: "Goal completed", "needs-input": "Goal needs you", blocked: "Goal blocked" } as const;
      end(decision.status, decision.detail, `${words[decision.status]}: ${decision.detail}`);
      return;
    }
    if (run.turn >= MAX_GOAL_TURNS) break;
    const wanted = decision.next.toLowerCase();
    const worker = members.find((bot) => bot.id !== coordinator.id && (crewAgentName(bot) === crewAgentName({ name: wanted }) || bot.name.toLowerCase() === wanted));
    if (!worker) {
      misses += 1;
      if (misses >= MAX_MISSES) { end("blocked", "Unknown specialist", `Goal blocked: ${coordinator.name} assigned steps to someone outside the channel three times.`); return; }
      note = `"${decision.next}" is not a specialist in this channel. Assign the step to one of the names listed.`;
      continue;
    }
    const key = `${worker.id}\n${decision.instruction.toLowerCase()}`;
    const times = (repeats.get(key) ?? 0) + 1;
    repeats.set(key, times);
    if (times >= MAX_REPEATS) { end("blocked", "Repeated step", `Goal blocked: the same step went to ${worker.name} three times.`); return; }
    run.turn += 1;
    engine.row(room, "goal", `${coordinator.name} → ${worker.name}: ${decision.instruction.slice(0, 200)}`, coordinator.id);
    const step = await attempt(() => engine.member(room, channel, {
      botId: worker.id, origin: "goal", goalId: run.id, fromId: coordinator.id, brief: decision.instruction, prompt: decision.instruction,
      instructions: (context) => workerInstructions(channel, worker, coordinator, goal, context),
    }));
    if (step.status === "aborted") { end("stopped", "", "Goal run stopped."); return; }
    lastResult = visibleText(step.text);
  }
  end("limit-reached", "", `Paused at the ${MAX_GOAL_TURNS}-turn safety limit. Send the goal again to continue.`);
}
