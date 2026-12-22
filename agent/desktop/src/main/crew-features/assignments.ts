import { randomUUID } from "node:crypto";
import { crewAgentName } from "../../shared.js";
import { AssignmentBook, teammateQuestionRule, type Assignment, type HandOffRun } from "../crew/assignments.js";
import { assignmentTools, type AddCustomServer } from "../crew/assignments-tools.js";
import { CredentialVault, type CredentialRequest } from "../crew/credential-vault.js";
import { defineCrewFeature, type CrewFeatureContext, type CrewRunPlan } from "./types.js";

export type { Assignment, CredentialRequest };

/** What the renderer's assignment and credential cards call (`crewFeature<AssignmentsApi>("assignments")`). */
export interface AssignmentsApi {
  /** Every hand-off of one conversation, oldest first. */
  list(conversationId: string): Promise<Assignment[]>;
  /** Answers a teammate's question: sends the answer to the lead, which hands the task back. */
  answer(conversationId: string, id: string, text: string): Promise<void>;
  credentialRequests(conversationId: string): Promise<CredentialRequest[]>;
  submitCredential(requestId: string, secret: string): Promise<void>;
  declineCredential(requestId: string): Promise<void>;
}

const TICK_MS = 5000;

interface State { book: AssignmentBook; vault: CredentialVault; plans: Map<string, CrewRunPlan>; ready: Promise<void> }
const states = new WeakMap<CrewFeatureContext, State>();
function stateFor(ctx: CrewFeatureContext): State {
  let state = states.get(ctx);
  if (state) return state;
  const changed = (conversationId: string) => ctx.emit("changed", { conversationId });
  const book = new AssignmentBook({
    read: () => ctx.readJson("assignments.json", null), write: (value) => ctx.writeJson("assignments.json", value),
    stop: (id) => ctx.app.stop(id), changed, report: (problem) => ctx.emit("problem", { problem }),
    now: () => Date.now(), id: () => randomUUID().slice(0, 8),
  });
  const vault = new CredentialVault({
    read: () => ctx.readJson("vault.json", null), write: (value) => ctx.writeJson("vault.json", value),
    get encryption() { return ctx.app.encryption; }, now: () => Date.now(),
  }, changed);
  states.set(ctx, state = { book, vault, plans: new Map(), ready: Promise.resolve() });
  return state;
}

/** The lead's run, from the plan its tools were made for. */
function handOffRun(plan: CrewRunPlan, runId: string): HandOffRun {
  return {
    chat: plan.chat, conversationId: plan.conversationId, runId,
    requester: { botId: plan.speaker.id, name: plan.speaker.name },
    teammates: plan.channel ? plan.teammates.map((bot) => ({ botId: bot.id, name: bot.name, agent: crewAgentName(bot) })) : null,
    requesterLevel: plan.speaker.settings.approval.level,
  };
}

/** The connector directory's add, when the app offers it to features. */
const customServers = (ctx: CrewFeatureContext): AddCustomServer | undefined => {
  try {
    const add = ctx.app.addCustomServer;
    return typeof add === "function" ? add.bind(ctx.app) : undefined;
  } catch { return undefined; }
};

/**
 * Assignments: every hand-off a bot makes with the subagent tool, recorded with its lifecycle,
 * admission checks, budgets and clocks, a report that reaches the requester once, the cascade
 * when the lead's run stops, and the restart policy. Also the bot tools over Crew's own data:
 * assignment status, usage limits, skills, MCP servers and secure credential requests.
 */
export const assignments = defineCrewFeature<AssignmentsApi>({
  id: "assignments",
  title: "Assignments",
  handlers: {
    list: async (ctx, conversationId) => {
      if (typeof conversationId !== "string") throw new Error("Choose a conversation.");
      await stateFor(ctx).ready;
      return stateFor(ctx).book.forConversation(conversationId);
    },
    answer: async (ctx, conversationId, id, text) => {
      if (typeof conversationId !== "string" || typeof id !== "string") throw new Error("Choose a question to answer.");
      if (typeof text !== "string" || !text.trim()) throw new Error("Type an answer first.");
      const { book } = stateFor(ctx);
      const record = book.get(id);
      if (!record || record.conversationId !== conversationId) throw new Error("This question is no longer open.");
      if (record.status !== "waiting" && record.status !== "needs_input") throw new Error("This question was already answered or closed.");
      const chat = ctx.chatFor(conversationId);
      if (!chat) throw new Error("This chat no longer exists.");
      await ctx.send(chat, `Answer for ${record.assignee.name} (assignment ${record.id}), who asked "${record.question ?? ""}": ${text.trim().slice(0, 4000)}`);
      await book.answered(id);
    },
    credentialRequests: (ctx, conversationId) => {
      if (typeof conversationId !== "string") throw new Error("Choose a conversation.");
      return stateFor(ctx).vault.requests(conversationId);
    },
    submitCredential: (ctx, requestId, secret) => {
      if (typeof requestId !== "string") throw new Error("Choose a request.");
      return stateFor(ctx).vault.submit(requestId, secret);
    },
    declineCredential: (ctx, requestId) => {
      if (typeof requestId !== "string") throw new Error("Choose a request.");
      stateFor(ctx).vault.decline(requestId);
    },
  },
  tools: (plan, ctx) => {
    const state = stateFor(ctx);
    state.plans.set(plan.conversationId, plan);
    return assignmentTools(plan, { app: ctx.app, book: state.book, vault: state.vault, addCustomServer: customServers(ctx) });
  },
  instructions: (plan, ctx) => [plan.teammates.length ? teammateQuestionRule(plan.speaker.settings.approval.level) : undefined,
    stateFor(ctx).book.reportsFor(plan.conversationId)].filter(Boolean).join("\n\n") || undefined,
  async onReady(ctx) {
    const state = stateFor(ctx);
    state.ready = state.book.load();
    await state.ready;
    const { book, plans } = state;
    // Events, run endings and reviews change the same records: apply them in the order they came.
    let queue: Promise<unknown> = Promise.resolve();
    const serial = <T>(action: () => Promise<T>): Promise<T> => {
      const next = queue.then(action);
      queue = next.catch((error: Error) => ctx.emit("problem", { problem: error.message }));
      return next;
    };
    const runOf = (conversationId: string, runId: string) => {
      const plan = plans.get(conversationId);
      return plan ? handOffRun(plan, runId) : null;
    };
    ctx.app.listen({
      review: async (run, request) => {
        if (request.tool !== "subagent") return;
        const handOff = runOf(run.conversationId, run.runId);
        if (!handOff) return;
        const verdict = await serial(() => book.review(handOff, request.tool, request.arguments));
        if (!verdict.ok) throw new Error(verdict.reason);
      },
      events: (run, events) => {
        if (!events.some((event) => event.type === "tool_start" || event.type === "tool_update" || event.type === "tool_end")) return;
        void serial(() => book.events(runOf(run.conversationId, run.runId), run.conversationId, run.runId, events)).catch(() => {});
      },
      started: (run) => { void serial(() => book.runStarted(run.conversationId)).catch(() => {}); },
      ended: (run) => { void serial(() => book.runEnded(run.conversationId, run.runId, run.status)).catch(() => {}); },
    });
    const timer = setInterval(() => { void serial(() => book.tick()).catch(() => {}); }, TICK_MS);
    timer.unref();
  },
});
