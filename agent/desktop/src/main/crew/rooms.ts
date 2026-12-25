import { randomUUID } from "node:crypto";
import type { RunEndStatus } from "../../../../src/runner/protocol.js";
import { crewAgentName, type CrewBot, type CrewChannel, type CrewRoster, type SkillRef, type Turn } from "../../shared.js";
import { parseMentions, addressableText, type MentionTarget } from "../../crew-mentions.js";
import {
  BUSY_WAIT_MS, CONTEXT_WARNING_TOKENS, COALESCE_MS, DEFAULT_ROOM_SETTINGS, type RoomThread, GOAL_COMMAND, MAX_DESCRIPTION, MAX_HOPS, MAX_TURNS_PER_MEMBER, type GoalRun, type RoomQueued, type RoomRow, type RoomRowKind,
  type RoomRunMeta, type RoomSettings, type RoomState, type RoutingSettings, ROUTING_BUDGET_MS, ROUTING_COLD_AFTER_MS, ROUTING_COLD_BUDGET_MS,
} from "../../crew-rooms.js";
import type { CrewGateway, CrewTurnRequest } from "../crew-features/types.js";
import { memberInstructions, passed, visibleText } from "./room-prompts.js";
import { firstLineTitle, modelTitle, RoomThreads, type ThreadHost } from "./room-threads.js";
import { recordDecision } from "./decisions.js";
import { routeMessage, type RouteVerdict } from "./routing.js";

/** Whether a member can take a turn now: free, busy in another conversation, or out (paused, gone). */
export type Availability = "free" | "busy" | "paused" | "unavailable";

/** What the round engine needs from the app. Injected so it can be tested without Electron. */
export interface RoomHost {
  roster(): CrewRoster;
  runTurn(request: CrewTurnRequest): Promise<{ conversationId: string; runId: string }>;
  history(conversationId: string): Promise<Turn[]>;
  stop(conversationId: string): Promise<void>;
  gateway(): Promise<CrewGateway | null>;
  routing(): Promise<RoutingSettings>;
  /** Departments by name and the bots in each, for @Department mentions. */
  departments(): Promise<{ name: string; botIds: string[] }[]>;
  saveSettings(channelId: string, settings: RoomSettings): Promise<void>;
  /** Hands text to a conversation's running turn; false when nothing runs there (or the run ended without taking it). */
  steer?(conversationId: string, text: string): Promise<boolean>;
  /** The channel's project folder when it no longer exists on disk (a run there could not start); null when it is there or private. */
  missingFolder?(channel: CrewChannel): Promise<string | null>;
  /** A conversation's own turn limit in minutes (the roster's one per-conversation setting), or undefined for the channel's. */
  turnLimit?(conversationId: string): number | undefined;
  /** A thread's log, by its conversation. */
  load(conversationId: string): Promise<RoomLog | null>;
  save(conversationId: string, log: RoomLog): Promise<void>;
  threads: ThreadHost;
  /**
   * Whether a member can answer now. The hook the run scheduler fills: a bot at its parallel limit
   * is "busy" and its channel turn waits (up to 30 minutes). Free when absent.
   */
  availability?(botId: string): Availability | Promise<Availability>;
  /** Thread titles from a small model; for tests. */
  title?: typeof modelTitle;
  changed(channelId: string): void;
  report(error: Error): void;
  route?: typeof routeMessage;
  now?(): number;
}

/** What a channel keeps between launches: why each run started, its rows, goal runs and queue. */
export interface RoomLog {
  runs: Record<string, RoomRunMeta>; rows: RoomRow[]; goals: GoalRun[]; queue: RoomQueued[]; sticky?: string;
  /** Members already told their context is large here, and those already asked again for a summary. */
  warned?: string[]; reasked?: string[];
}
type Job = { kind: "user"; item: RoomQueued; skill?: SkillRef } | { kind: "wake"; botIds: string[]; fromId: string; text: string; tasks?: Record<string, string> };
/** One member turn's outcome. */
/** The message a member gets for work another member handed it with coordinate_bots. */
export const handOffPrompt = (from: string, channel: string, task: string) => `${from} handed you this in "${channel}": ${task}`;
/** Whether a run's message was handed-over work: its failure is reported to the bot that handed it, not to Problems. */
export const isHandOffPrompt = (prompt: string) => /^.{1,80} handed you this in "[^"]{1,200}": /s.test(prompt);

export interface TurnResult { status: RunEndStatus | "skipped"; text: string; delegated: boolean; runId?: string }
export interface MemberTurn {
  botId: string;
  origin: RoomRunMeta["origin"];
  prompt: string;
  hop?: number;
  turn?: number;
  of?: number;
  fromId?: string;
  brief?: string;
  routed?: { probability: number };
  routingTimedOut?: true;
  goalId?: string;
  skill?: SkillRef;
  delegate?: boolean;
  /** The member's instructions for this turn, from the channel's recent lines; member instructions otherwise. */
  instructions?: (context: string[]) => string;
  /** Called once its run launched. */
  launched?: () => void;
  /** A second try asking for a short result. */
  reask?: boolean;
}

const MAX_ROWS = 300;
const BUSY_POLL_MS = 2000;
const MAX_RUN_LOG = 2000;
const HOLD_WORDS = /^(?:stop|hold|wait|pause|hold on)$/i;
const RESUME_WORDS = /^(?:resume|continue|go on|go ahead|carry on|unhold)$/i;

class Room {
  log: RoomLog = { runs: {}, rows: [], goals: [], queue: [] };
  jobs: Job[] = [];
  working = false;
  current?: { botId: string; runId?: string };
  waiting: string[] = [];
  /** Bumped by Stop: a round started before it ends at its next step. */
  generation = 0;
  routingProblem?: string;
  busy: { botId: string; since: number }[] = [];
  loaded: Promise<void> | null = null;
  constructor(readonly channelId: string, readonly conversationId: string) {}
}

/** Runs channel rounds: who answers a message, in what order, and the mention chains between bots. */
export class RoomEngine {
  private readonly rooms = new Map<string, Room>();
  private readonly endings = new Map<string, (status: RunEndStatus) => void>();
  private readonly early = new Map<string, RunEndStatus>();
  readonly threads: RoomThreads;
  /** When the last routing call started: a long pause makes the next connection cold. */
  private routedAt: number | undefined;
  constructor(readonly host: RoomHost) { this.threads = new RoomThreads(host.threads); }

  private now(): number { return this.host.now?.() ?? Date.now(); }
  /** A thread's room; the channel's main thread when `conversationId` is absent. */
  async room(channelId: string, conversationId?: string): Promise<Room> {
    const channel = this.channel(channelId);
    const id = await this.threads.conversation(channel, conversationId);
    let room = this.rooms.get(id);
    if (!room) { room = new Room(channel.id, id); this.rooms.set(id, room); }
    room.loaded ??= this.host.load(id).then((log) => { if (log) room!.log = { ...room!.log, ...log }; });
    await room.loaded;
    return room;
  }
  /** The member answering in a thread now, for the feed. */
  working(conversationId: string): string | undefined { return this.rooms.get(conversationId)?.current?.botId; }
  /** Work handed to members that has not started yet, in this thread: bot ids and tasks. */
  pending(conversationId: string): { botId: string; fromId: string; task: string }[] {
    return (this.rooms.get(conversationId)?.jobs ?? []).flatMap((job) => job.kind === "wake" ? job.botIds.map((botId) => ({ botId, fromId: job.fromId, task: job.tasks?.[botId] ?? job.text })) : []);
  }
  /** Runs of a thread with why they started, for tools that report on handed-out work. */
  async runs(channelId: string, conversationId: string): Promise<Record<string, RoomRunMeta>> {
    return structuredClone((await this.room(channelId, conversationId)).log.runs);
  }
  /** Why each run of a thread started and who answered it, for the feed. */
  origins(conversationId: string): { origins: Record<string, string>; botOf: Record<string, string> } {
    const runs = this.rooms.get(conversationId)?.log.runs ?? {};
    return { origins: Object.fromEntries(Object.entries(runs).map(([id, meta]) => [id, meta.origin])), botOf: Object.fromEntries(Object.entries(runs).map(([id, meta]) => [id, meta.botId])) };
  }
  private channel(channelId: string): CrewChannel {
    const channel = this.host.roster().channels.find((entry) => entry.id === channelId);
    if (!channel) throw new Error("This channel no longer exists.");
    return channel;
  }
  settings(channel: CrewChannel): RoomSettings {
    const saved = channel.extensions.rooms as Partial<RoomSettings> | undefined;
    return { ...DEFAULT_ROOM_SETTINGS, ...saved, holds: (saved?.holds ?? []).filter((id) => [channel.leadId, ...channel.memberIds].includes(id)) };
  }
  /** The channel's members in channel order: the lead, then the others. */
  members(channel: CrewChannel): CrewBot[] {
    const bots = this.host.roster().bots;
    return [channel.leadId, ...channel.memberIds].flatMap((id) => bots.filter((bot) => bot.id === id));
  }
  private persist(room: Room): void {
    room.log.rows = room.log.rows.slice(-MAX_ROWS);
    const runs = Object.entries(room.log.runs);
    if (runs.length > MAX_RUN_LOG) room.log.runs = Object.fromEntries(runs.slice(-MAX_RUN_LOG));
    void this.host.save(room.conversationId, room.log).catch((error: Error) => this.host.report(error));
    this.host.changed(room.channelId);
  }
  row(room: Room, kind: RoomRowKind, text: string, botId?: string): void {
    room.log.rows.push({ id: randomUUID(), at: this.now(), kind, text, ...(botId ? { botId } : {}) });
    this.persist(room);
  }

  /**
   * Channel conversations whose message waits to be answered: a member's turn waits for it to finish
   * elsewhere, or messages queue behind the round. For the sidebar's "Queued".
   */
  waitingConversations(): string[] {
    return [...this.rooms.values()].filter((room) => room.busy.length > 0 || room.log.queue.length > 0).map((room) => room.conversationId);
  }

  async state(channelId: string, conversationId?: string): Promise<RoomState> {
    const channel = this.channel(channelId);
    const room = await this.room(channelId, conversationId);
    const context: Record<string, number> = {};
    for (const meta of Object.values(room.log.runs)) if (meta.contextTokens !== undefined) context[meta.botId] = meta.contextTokens;
    const thread = (await this.threads.list(channel)).find((entry) => entry.conversationId === room.conversationId);
    return {
      channelId, conversationId: room.conversationId, settings: this.settings(channel), working: room.working, ...(room.current ? { current: room.current.botId } : {}),
      context, busy: structuredClone(room.busy), ...(thread ? { thread } : {}),
      waiting: [...room.waiting], queue: structuredClone(room.log.queue), rows: structuredClone(room.log.rows), runs: structuredClone(room.log.runs),
      goals: structuredClone(room.log.goals), ...(room.log.sticky ? { sticky: room.log.sticky } : {}),
      ...(room.routingProblem && channel.responder === "auto" ? { routingProblem: room.routingProblem } : {}),
    };
  }

  /** A run of some conversation ended; a member turn waiting on it continues. */
  ended(runId: string, status: RunEndStatus): void {
    const resolve = this.endings.get(runId);
    if (resolve) { this.endings.delete(runId); resolve(status); } else this.early.set(runId, status);
  }
  private waitEnd(runId: string): Promise<RunEndStatus> {
    const early = this.early.get(runId);
    if (early) { this.early.delete(runId); return Promise.resolve(early); }
    return new Promise((resolve) => this.endings.set(runId, resolve));
  }

  /** Mention targets of a channel: its members (by name or agent name) and its departments. */
  async targets(channel: CrewChannel): Promise<MentionTarget[]> {
    const members = this.members(channel);
    const ids = new Set(members.map((bot) => bot.id));
    const departments = await this.host.departments().catch(() => []);
    return [
      ...members.map((bot) => ({ id: bot.id, name: bot.name, aliases: [crewAgentName(bot)] })),
      ...departments.flatMap((department) => {
        const botIds = department.botIds.filter((id) => ids.has(id));
        return botIds.length ? [{ id: `department:${department.name}`, name: department.name, botIds }] : [];
      }),
    ];
  }
  /** Roster bots outside the channel that a text names. */
  private outsiders(channel: CrewChannel, text: string): CrewBot[] {
    const inside = new Set([channel.leadId, ...channel.memberIds]);
    const others = this.host.roster().bots.filter((bot) => !inside.has(bot.id));
    const named = parseMentions(text, others.map((bot) => ({ id: bot.id, name: bot.name, aliases: [crewAgentName(bot)] }))).botIds;
    return others.filter((bot) => named.includes(bot.id));
  }

  /**
   * Takes a message the user sent to a channel. Resolves once its first turn launched (or the message
   * was queued, or woke nobody); rejects when that first launch fails, so the user keeps the draft.
   */
  async post(channel: CrewChannel, text: string, skill?: SkillRef, conversationId?: string, steer = false): Promise<boolean | "steered"> {
    const room = await this.room(channel.id, conversationId);
    if (steer && !skill && room.working && room.current) {
      if (await this.steerMember(room, channel, text)) return "steered";
    }
    // A person's line reopens a closed thread and cancels a bot's pending close.
    const thread = (await this.threads.list(channel)).find((entry) => entry.conversationId === room.conversationId);
    if (thread?.closedAt || thread?.closing) {
      const wasClosed = !!thread.closedAt;
      await this.threads.update(channel, room.conversationId, (entry) => { delete entry.closedAt; delete entry.closedBy; delete entry.closing; });
      if (wasClosed) this.row(room, "reopened", "You reopened this thread.");
    }
    if (await this.holdCommand(room, channel, text)) return true;
    // A new thread is named by its first line at once (the model may rename it after the first turn).
    if (thread && !thread.title && room.conversationId !== channel.conversationId) {
      await this.threads.update(channel, room.conversationId, (entry) => { if (!entry.title) { entry.title = firstLineTitle(text); entry.titledBy = "first-line"; entry.lastAt = this.now(); } });
    }
    const item: RoomQueued = { id: randomUUID(), text, at: this.now(), count: 1 };
    if (room.working) {
      const last = room.log.queue.at(-1);
      const job = room.jobs.findLast((entry) => entry.kind === "user");
      if (last && job?.kind === "user" && job.item.id === last.id && item.at - last.at <= COALESCE_MS && !GOAL_COMMAND.test(text) && !GOAL_COMMAND.test(last.text)) {
        last.text = `${last.text}\n\n${text}`; last.count += 1; last.at = item.at;
      } else {
        room.log.queue.push(item);
        room.jobs.push({ kind: "user", item, ...(skill ? { skill } : {}) });
      }
      this.persist(room);
      return true;
    }
    let launched!: (value: boolean) => void, failed!: (error: Error) => void;
    const first = new Promise<boolean>((resolve, reject) => { launched = resolve; failed = reject; });
    room.working = true;
    this.host.changed(room.channelId);
    void this.drain(room, { kind: "user", item, ...(skill ? { skill } : {}) }, { launched, failed });
    return first;
  }

  /**
   * Steers the member answering now with the person's line. An unnamed line steers the lead, or a member
   * answering the person's own message; a member doing work another bot handed it is steered only when
   * the line names it. A line that cannot steer gets a row and goes on as a new message.
   */
  private async steerMember(room: Room, channel: CrewChannel, text: string): Promise<boolean> {
    const current = room.current!;
    const bot = this.members(channel).find((entry) => entry.id === current.botId);
    if (!bot) return false;
    const named = parseMentions(text, await this.targets(channel)).botIds;
    const origin = current.runId ? room.log.runs[current.runId]?.origin : undefined;
    const addressed = named.includes(bot.id) || (!named.length && (bot.id === channel.leadId || origin === "user"));
    if (!addressed) {
      this.row(room, "steer", named.length
        ? `${bot.name} is answering now, not who you named, so this was sent as a new message.`
        : `${bot.name} is working on what a teammate handed it, so this was sent as a new message. Name @${crewAgentName(bot)} to steer it.`, bot.id);
      return false;
    }
    if (current.runId && await this.host.steer?.(room.conversationId, text)) return true;
    this.row(room, "steer", `${bot.name} had finished its turn, so this was sent as a new message.`, bot.id);
    return false;
  }

  /** Wakes members of a channel for a bot that posted there (post_to_room); queued behind a running round. */
  async wake(channelId: string, botIds: string[], fromId: string, text: string, conversationId?: string, tasks?: Record<string, string>): Promise<void> {
    const room = await this.room(channelId, conversationId);
    const job: Job = { kind: "wake", botIds, fromId, text, ...(tasks ? { tasks } : {}) };
    if (room.working) { room.jobs.push(job); return; }
    room.working = true;
    void this.drain(room, job);
  }

  /** Runs a job, then every job queued behind it, one at a time. */
  private async drain(room: Room, job: Job, first?: { launched(value: boolean): void; failed(error: Error): void }): Promise<void> {
    let next: Job | undefined = job;
    while (next) {
      const generation = room.generation;
      try {
        if (next.kind === "user") {
          const id = next.item.id;
          room.log.queue = room.log.queue.filter((entry) => entry.id !== id);
          await this.runUser(room, next.item.text, next.skill, first);
        } else await this.runWake(room, next);
      } catch (error) {
        if (first) first.failed(error as Error); else this.host.report(error as Error);
      }
      first?.launched(true);
      first = undefined;
      room.current = undefined; room.waiting = [];
      if (generation !== room.generation) room.jobs = room.jobs.filter((entry) => entry.kind === "user" && room.log.queue.some((item) => item.id === entry.item.id));
      next = room.jobs.shift();
    }
    room.working = false;
    this.persist(room);
  }

  /** "@Nova stop" holds Nova; "@Nova resume" lets it answer again. Acts at once, even while the channel works. */
  private async holdCommand(room: Room, channel: CrewChannel, text: string): Promise<boolean> {
    const targets = await this.targets(channel);
    const named = parseMentions(text, targets).botIds;
    const spellings = targets.flatMap((target) => [target.name, ...(target.aliases ?? [])]).sort((a, b) => b.length - a.length);
    let rest = addressableText(text);
    for (const spelling of spellings) rest = rest.replace(new RegExp(`@${spelling.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![\\p{L}\\p{N}_-])`, "giu"), " ");
    rest = rest.replace(/[\s,.!:;]+/g, " ").trim();
    const hold = HOLD_WORDS.test(rest), resume = RESUME_WORDS.test(rest);
    if (!named.length || (!hold && !resume)) return false;
    const settings = this.settings(channel);
    const holds = hold ? [...new Set([...settings.holds, ...named])] : settings.holds.filter((id) => !named.includes(id));
    await this.host.saveSettings(channel.id, { ...settings, holds });
    const names = this.members(channel).filter((bot) => named.includes(bot.id)).map((bot) => bot.name);
    room.log.rows.push({ id: randomUUID(), at: this.now(), kind: "message", text });
    this.row(room, hold ? "held" : "resumed", hold ? `${list(names)} ${names.length > 1 ? "are" : "is"} held: no answers until you resume ${names.length > 1 ? "them" : "it"}.` : `${list(names)} can answer again.`);
    if (hold && room.current && named.includes(room.current.botId)) await this.host.stop(room.conversationId);
    room.waiting = room.waiting.filter((id) => !(hold && named.includes(id)));
    return true;
  }

  /** Who answers the user's message, by mentions, the responder rule and holds. */
  private async responders(room: Room, channel: CrewChannel, text: string): Promise<{ ids: string[]; routed?: { probability: number }; routingTimedOut?: true; refused?: boolean }> {
    const members = this.members(channel);
    const mentions = parseMentions(text, await this.targets(channel));
    for (const bot of this.outsiders(channel, text)) this.row(room, "outsider", `${bot.name} isn't in this channel, so that mention didn't reach them. Add them to the channel to bring them in.`, bot.id);
    if (mentions.ambiguous.length) {
      const entry = mentions.ambiguous[0]!;
      this.row(room, "ambiguous", `${entry.ids.length} names here match "${entry.name}". Pick one from the @ menu.`);
      return { ids: [], refused: true };
    }
    let ids: string[] = [];
    let routed: { probability: number } | undefined;
    let routingTimedOut: true | undefined;
    if (mentions.everyone) ids = members.map((bot) => bot.id);
    else if (mentions.botIds.length) ids = mentions.botIds;
    else if (this.settings(channel).dm) {
      // A bot-to-bot channel: whoever spoke last answers, else its first member.
      const last = Object.values(room.log.runs).at(-1)?.botId;
      ids = [members.find((bot) => bot.id === last)?.id ?? members[0]!.id];
    } else switch (channel.responder) {
      case "lead": ids = [channel.leadId]; break;
      case "everyone": ids = members.map((bot) => bot.id); break;
      case "mentioned": ids = []; break;
      case "auto": {
        const picked = await this.autoPick(room, channel, members, text);
        ids = picked.ids; routed = picked.routed; routingTimedOut = picked.timedOut;
        break;
      }
    }
    if (channel.responder === "auto") {
      if (!mentions.everyone && mentions.botIds.length === 1) room.log.sticky = mentions.botIds[0];
      else if (mentions.everyone || mentions.botIds.length > 1) delete room.log.sticky;
    }
    const holds = this.settings(channel).holds;
    const held = ids.filter((id) => holds.includes(id));
    if (held.length) {
      const names = members.filter((bot) => held.includes(bot.id)).map((bot) => bot.name);
      this.row(room, "held", `${list(names)} ${names.length > 1 ? "are" : "is"} held, so ${names.length > 1 ? "they skip" : "it skips"} this message.`);
    }
    return { ids: ids.filter((id) => !holds.includes(id)), ...(routed ? { routed } : {}), ...(routingTimedOut ? { routingTimedOut } : {}) };
  }

  /** "Pick automatically": the member the user last named alone, else the router's pick, else the lead. */
  private async autoPick(room: Room, channel: CrewChannel, members: CrewBot[], text: string): Promise<{ ids: string[]; routed?: { probability: number }; timedOut?: true }> {
    if (room.log.sticky && members.some((bot) => bot.id === room.log.sticky)) return { ids: [room.log.sticky] };
    const routing = await this.host.routing();
    if (!routing.enabled) { room.routingProblem = "Automatic picking is off in Settings, so the lead answers plain messages."; return { ids: [channel.leadId] }; }
    const gateway = await this.host.gateway();
    if (!gateway) return { ids: [channel.leadId] };
    // A cold connection (the session's first routing call, or the first after a pause) gets longer to answer.
    const started = this.now();
    const cold = this.routedAt === undefined || started - this.routedAt > ROUTING_COLD_AFTER_MS;
    this.routedAt = started;
    const verdict: RouteVerdict = await (this.host.route ?? routeMessage)({ gateway, model: routing.model, channelName: channel.name, members, recent: await this.context(room, channel), message: text,
      budgetMs: cold ? ROUTING_COLD_BUDGET_MS : ROUTING_BUDGET_MS });
    room.routingProblem = verdict.kind === "fallback" && (verdict.reason === "error" || verdict.reason === "timeout") ? "The routing model did not answer in time, so the lead answers." : undefined;
    // Diagnostics' decisions log: who the message went to and how sure the routing model was (no text).
    if (verdict.kind === "member") recordDecision({ kind: "route", channelId: channel.id, botId: verdict.botId, probability: verdict.probability });
    else if (verdict.kind === "everyone") recordDecision({ kind: "route", channelId: channel.id, everyone: true, probability: verdict.probability });
    else recordDecision({ kind: "route", channelId: channel.id, botId: channel.leadId, fallback: verdict.reason, ...verdict.probability !== undefined ? { probability: verdict.probability } : {} });
    if (verdict.kind === "member") return { ids: [verdict.botId], routed: { probability: verdict.probability } };
    if (verdict.kind === "everyone") return { ids: members.map((bot) => bot.id), routed: { probability: verdict.probability } };
    return { ids: [channel.leadId], ...(verdict.kind === "fallback" && verdict.reason === "timeout" ? { timedOut: true as const } : {}) };
  }

  private async runUser(room: Room, text: string, skill: SkillRef | undefined, first?: { launched(value: boolean): void }): Promise<void> {
    const channel = this.channel(room.channelId);
    const gone = await this.host.missingFolder?.(channel);
    if (gone) {
      room.log.rows.push({ id: randomUUID(), at: this.now(), kind: "message", text });
      this.row(room, "refused", `The channel's folder ${gone} no longer exists. Choose another folder in the channel's Room settings, then send again.`);
      return;
    }
    if (GOAL_COMMAND.test(text) && this.settings(channel).dm) {
      this.row(room, "refused", "Finish together runs in channels, not in a conversation between two bots.");
      return;
    }
    if (GOAL_COMMAND.test(text)) {
      const { runGoal } = await import("./goal-run.js");
      await runGoal(this, room, channel, text.replace(GOAL_COMMAND, "").trim(), () => first?.launched(true));
      return;
    }
    const generation = room.generation;
    const { ids, routed, routingTimedOut, refused } = await this.responders(room, channel, text);
    if (!ids.length) {
      room.log.rows.push({ id: randomUUID(), at: this.now(), kind: "message", text });
      if (!refused && channel.responder !== "mentioned") this.row(room, "nobody", "No active member can answer: resume a held bot or add one to the channel.");
      else this.persist(room);
      return;
    }
    const turns = Math.min(MAX_TURNS_PER_MEMBER, Math.max(1, this.settings(channel).turns));
    const spoken = new Set<string>();
    let promptUsed = false;
    for (let pass = 1; pass <= turns; pass += 1) {
      room.waiting = [...ids];
      const answered = new Set<string>();
      for (const botId of ids) {
        if (generation !== room.generation) return;
        room.waiting = room.waiting.filter((id) => id !== botId);
        // A member a mention already woke in this pass has had its say.
        if (answered.has(botId)) continue;
        const result = await this.member(room, channel, {
          botId, origin: promptUsed ? "round" : "user", skill: promptUsed ? undefined : skill,
          prompt: promptUsed ? `It's your turn in "${channel.name}". Answer the user's latest message, building on what the others said.` : text,
          ...(turns > 1 ? { turn: pass, of: turns } : {}), ...(routed && !promptUsed ? { routed } : {}), ...(routingTimedOut && !promptUsed ? { routingTimedOut } : {}),
          delegate: channel.responder === "lead" && botId === channel.leadId,
          launched: () => first?.launched(true),
        });
        promptUsed ||= result.status !== "skipped";
        if (result.status === "aborted") return;
        spoken.add(botId);
        const heard = new Set(spoken);
        await this.follow(room, channel, botId, result, 1, spoken, generation);
        for (const id of spoken) if (!heard.has(id)) answered.add(id);
      }
    }
  }

  private async runWake(room: Room, job: Extract<Job, { kind: "wake" }>): Promise<void> {
    const channel = this.channel(room.channelId);
    const from = this.host.roster().bots.find((bot) => bot.id === job.fromId);
    const spoken = new Set<string>([job.fromId]);
    const generation = room.generation;
    room.waiting = [...job.botIds];
    for (const botId of job.botIds) {
      if (generation !== room.generation) return;
      room.waiting = room.waiting.filter((id) => id !== botId);
      const task = job.tasks?.[botId];
      const result = await this.member(room, channel, { botId, origin: "post", fromId: job.fromId, hop: 1, brief: task ?? job.text,
        prompt: task ? handOffPrompt(from?.name ?? "A teammate", channel.name, task) : `${from?.name ?? "A teammate"} posted in "${channel.name}" and mentioned you: ${job.text}` });
      spoken.add(botId);
      if (task && (result.status === "error" || result.status === "limit") && result.runId) {
        // The bot that handed the work over hears why it failed (its next turn reads this line); it is not a Problems row.
        const events = (await this.host.history(room.conversationId).catch(() => [])).find((turn) => turn.id === result.runId)?.events ?? [];
        const error = events.findLast((event) => event.type === "error");
        const name = this.members(channel).find((bot) => bot.id === botId)?.name ?? "A member";
        const why = error?.type === "error" ? error.message.split("\n")[0]!.slice(0, 300) : result.status === "limit" ? "It reached its step limit before finishing." : "The run stopped with an error.";
        this.row(room, "handoff_failed", `${name} couldn't finish what ${from?.name ?? "a teammate"} handed over: ${why}`, botId);
      }
      await this.follow(room, channel, botId, result, 2, spoken, generation);
    }
  }

  /** Follows the @mentions of a member's reply: each named member answers next, up to six hops. */
  private async follow(room: Room, channel: CrewChannel, fromId: string, result: TurnResult, hop: number, spoken: Set<string>, generation: number): Promise<void> {
    if (result.status !== "complete" || result.delegated || passed(result.text) || !result.runId) return;
    const visible = visibleText(result.text);
    const mentions = parseMentions(visible, await this.targets(channel));
    for (const bot of this.outsiders(channel, visible)) this.row(room, "outsider", `${bot.name} isn't in this channel, so that mention didn't reach them. Add them to the channel to bring them in.`, bot.id);
    const named = mentions.botIds.filter((id) => id !== fromId);
    // @everyone wakes only members who have not spoken in this round; a member named by name always answers.
    const woken = [...named, ...(mentions.everyone ? this.members(channel).map((bot) => bot.id).filter((id) => id !== fromId && !spoken.has(id) && !named.includes(id)) : [])];
    const meta = room.log.runs[result.runId];
    if (meta && woken.length) { meta.addressees = woken; this.persist(room); }
    if (!woken.length) return;
    if (hop > MAX_HOPS) { this.row(room, "limit", `Stopped following mentions after ${MAX_HOPS} hops. Mention a bot yourself to continue.`); return; }
    const holds = this.settings(channel).holds;
    const from = this.host.roster().bots.find((bot) => bot.id === fromId);
    for (const botId of woken) {
      if (generation !== room.generation) return;
      if (holds.includes(botId)) {
        const bot = this.members(channel).find((entry) => entry.id === botId);
        this.row(room, "held", `${bot?.name ?? "A member"} is held, so ${from?.name ?? "the mention"} didn't reach it.`, botId);
        continue;
      }
      const next = await this.member(room, channel, { botId, origin: "mention", fromId, hop, brief: visible,
        prompt: `${from?.name ?? "A teammate"} mentioned you in "${channel.name}". Answer them.` });
      spoken.add(botId);
      if (next.status === "aborted") return;
      await this.follow(room, channel, botId, next, hop + 1, spoken, generation);
    }
  }

  /** The channel's lines so far, oldest first ("Name: text"): the user's messages, replies and posts. */
  async context(room: Room, channel: CrewChannel): Promise<string[]> {
    const bots = this.host.roster().bots;
    const name = (id: string | undefined) => bots.find((bot) => bot.id === id)?.name ?? "A bot";
    const lines: { at: number; text: string }[] = [];
    const seed = (await this.threads.list(channel)).find((entry) => entry.conversationId === room.conversationId)?.seed ?? [];
    lines.push(...seed.map((text) => ({ at: 0, text })));
    for (const turn of await this.host.history(room.conversationId)) {
      const at = turn.events[0]?.ts ?? 0;
      const meta = room.log.runs[turn.id];
      const start = turn.events.find((event) => event.type === "run_start");
      if ((!meta || meta.origin === "user") && start?.type === "run_start" && start.prompt.trim()) lines.push({ at, text: `User: ${start.prompt.replace(GOAL_COMMAND, "").trim()}` });
      const text = turn.events.flatMap((event) => event.type === "text" ? [event.delta] : []).join("");
      if (!passed(text)) lines.push({ at: at + 1, text: `${name(meta?.botId ?? channel.leadId)}: ${visibleText(text)}` });
    }
    for (const row of room.log.rows) {
      if (row.kind === "message") lines.push({ at: row.at, text: `User: ${row.text}` });
      if (row.kind === "posted" || row.kind === "handoff_failed") lines.push({ at: row.at, text: row.text });
    }
    return lines.sort((a, b) => a.at - b.at).map((entry) => entry.text);
  }

  /** Waits while a member is busy in another conversation (up to 30 minutes); false when it cannot answer. */
  private async available(room: Room, bot: CrewBot, generation: number, waiting?: () => void): Promise<boolean> {
    const ask = async () => await this.host.availability?.(bot.id) ?? "free";
    let state = await ask();
    if (state === "paused") { this.row(room, "skipped", `${bot.name} is paused with its department, so it was skipped this round.`, bot.id); return false; }
    if (state === "unavailable") { this.row(room, "skipped", `${bot.name} is no longer available, so it was skipped this round.`, bot.id); return false; }
    if (state === "free") return true;
    const since = this.now();
    room.busy.push({ botId: bot.id, since });
    this.row(room, "busy", `${bot.name} is finishing another conversation and will reply here when free.`, bot.id);
    waiting?.();
    try {
      while (state === "busy" && this.now() - since < BUSY_WAIT_MS && generation === room.generation) {
        await new Promise((resolve) => setTimeout(resolve, BUSY_POLL_MS));
        state = await ask();
      }
    } finally { room.busy = room.busy.filter((entry) => entry.botId !== bot.id); this.host.changed(room.channelId); }
    if (state === "free") return generation === room.generation;
    if (state === "busy" && generation === room.generation) this.row(room, "busy", `${bot.name} stayed busy for ${Math.round(BUSY_WAIT_MS / 60_000)} minutes, so it was skipped this round.`, bot.id);
    return false;
  }

  /** One member's turn: starts its run in the thread, waits for it (within the turn limit) and reads its reply. */
  async member(room: Room, channel: CrewChannel, turn: MemberTurn): Promise<TurnResult> {
    const members = this.members(channel);
    const bot = members.find((entry) => entry.id === turn.botId);
    if (!bot) { this.row(room, "skipped", "A member left the channel, so it was skipped this round."); return { status: "skipped", text: "", delegated: false }; }
    if (!await this.available(room, bot, room.generation, turn.launched)) {
      if (turn.origin === "user") turn.launched?.();
      return { status: "skipped", text: "", delegated: false };
    }
    room.current = { botId: bot.id };
    this.host.changed(room.channelId);
    const context = await this.context(room, channel);
    const from = members.find((entry) => entry.id === turn.fromId) ?? this.host.roster().bots.find((entry) => entry.id === turn.fromId);
    const instructions = turn.instructions?.(context) ?? memberInstructions(channel, bot, members, {
      context, ...(turn.origin === "mention" && from && turn.brief ? { mentionedBy: { name: from.name, hop: turn.hop ?? 1, text: turn.brief } } : {}),
      ...(turn.turn ? { turn: turn.turn, of: turn.of } : {}),
    }, turn.delegate === true);
    let runId: string;
    try {
      ({ runId } = await this.host.runTurn({ channelId: channel.id, speakerId: bot.id, prompt: turn.prompt, instructions, delegate: turn.delegate === true,
        ...(room.conversationId === channel.conversationId ? {} : { conversationId: room.conversationId }), ...(turn.skill ? { skill: turn.skill } : {}) }));
    } catch (error) {
      if (turn.origin === "user") {
        // The last speaker's run has not finished stopping: say so rather than queue a second start.
        if (/already working/.test((error as Error).message)) throw new Error(`${room.current?.botId === bot.id ? bot.name : "The last speaker"} is still stopping. This message was not sent; send it again in a moment.`);
        throw error;
      }
      this.row(room, "skipped", `${bot.name} couldn't start: ${(error as Error).message.replace(/\.$/, "")}. Skipped this round.`, bot.id);
      return { status: "skipped", text: "", delegated: false };
    }
    room.current = { botId: bot.id, runId };
    turn.launched?.();
    room.log.runs[runId] = {
      origin: turn.origin, botId: bot.id, startedAt: Date.now(), ...(turn.fromId ? { fromId: turn.fromId } : {}), ...(turn.hop ? { hop: turn.hop } : {}),
      ...(turn.turn ? { turn: turn.turn, of: turn.of } : {}), ...(turn.routed ? { routed: turn.routed } : {}), ...(turn.routingTimedOut ? { routingTimedOut: true } : {}),
      ...(turn.goalId ? { goalId: turn.goalId } : {}), ...(turn.brief ? { brief: turn.brief.slice(0, 600) } : {}), ...(turn.reask ? { reask: true } : {}),
    };
    this.persist(room);
    const thread = (await this.threads.list(channel)).find((entry) => entry.conversationId === room.conversationId);
    const limit = this.host.turnLimit?.(room.conversationId) ?? this.settings(channel).timeoutMinutes;
    let timedOut = false;
    const timer = setTimeout(() => { timedOut = true; void this.host.stop(room.conversationId).catch(() => {}); }, limit * 60_000);
    const status = await this.waitEnd(runId);
    clearTimeout(timer);
    room.log.runs[runId]!.ended = status;
    const turnEvents = (await this.host.history(room.conversationId)).find((entry) => entry.id === runId)?.events ?? [];
    const text = turnEvents.flatMap((event) => event.type === "text" ? [event.delta] : []).join("");
    const delegated = turnEvents.some((event) => event.type === "tool_start" && event.name === "subagent");
    const worked = turnEvents.some((event) => event.type === "tool_start");
    const lastCall = turnEvents.findLast((event) => event.type === "turn");
    if (lastCall?.type === "turn") room.log.runs[runId]!.contextTokens = lastCall.inputTokens;
    await this.afterTurn(room, channel, bot, thread, turn, lastCall?.type === "turn" ? lastCall.inputTokens : undefined);
    if (timedOut) this.row(room, "timeout", `${bot.name} ran past the ${limit}-minute turn limit and was stopped.`, bot.id);
    else if (status === "complete" && !visibleText(text) && worked && !delegated && turn.origin !== "goal" && !turn.reask) {
      // It worked but said nothing: ask once per thread for a short result.
      if (!(room.log.reasked ?? []).includes(bot.id)) {
        room.log.reasked = [...room.log.reasked ?? [], bot.id];
        this.row(room, "summary", `${bot.name} finished without a summary. Asking for a short result.`, bot.id);
        const again = await this.member(room, channel, { botId: bot.id, origin: "round", reask: true, prompt: "Reply now with one short message (1 to 3 lines): what you did and the result. Do not use tools." });
        if (again.status === "complete" && !visibleText(again.text)) this.row(room, "summary", `${bot.name} finished without a summary.`, bot.id);
        return again;
      }
      this.row(room, "summary", `${bot.name} finished without a summary.`, bot.id);
    } else if (status === "complete" && passed(text) && !delegated && turn.origin !== "goal") this.row(room, "passed", `${bot.name} passed.`, bot.id);
    return { status: timedOut ? "aborted" : status, text, delegated, runId };
  }

  /** After a turn: the thread's reply mark and title, a pending close, and a context warning. */
  private async afterTurn(room: Room, channel: CrewChannel, bot: CrewBot, thread: RoomThread | undefined, turn: MemberTurn, tokens: number | undefined): Promise<void> {
    if (thread) {
      const title = thread.titledBy === "first-line" && turn.origin === "user" ? thread.title : "";
      // close_thread runs during the turn, so the pending close is read from the stored entry, not the snapshot.
      let closing: string | undefined;
      await this.threads.update(channel, room.conversationId, (entry) => {
        entry.lastAt = this.now(); entry.unread = true;
        closing = entry.closing;
        if (closing) { entry.closedAt = this.now(); entry.closedBy = closing; delete entry.closing; }
      }).catch((error: Error) => this.host.report(error));
      if (closing) this.row(room, "closed", `${bot.name} closed this thread.`, bot.id);
      if (title) void this.retitle(channel, room).catch(() => {});
    }
    if (tokens !== undefined && tokens >= CONTEXT_WARNING_TOKENS && !(room.log.warned ?? []).includes(bot.id)) {
      room.log.warned = [...room.log.warned ?? [], bot.id];
      this.row(room, "context", `${bot.name}'s context in this thread is ${Math.round(tokens / 1000)}k tokens. Continue in a fresh thread to start from its recent messages; nothing here is deleted.`, bot.id);
    }
  }

  /** Names a new thread with the small model, unless a person titled it. */
  private async retitle(channel: CrewChannel, room: Room): Promise<void> {
    const routing = await this.host.routing();
    const gateway = await this.host.gateway();
    if (!routing.enabled || !gateway) return;
    const current = (await this.threads.list(channel)).find((entry) => entry.conversationId === room.conversationId);
    const title = await (this.host.title ?? modelTitle)(gateway, routing.model, await this.context(room, channel), current?.title ?? "");
    if (title) await this.threads.update(channel, room.conversationId, (entry) => { if (entry.titledBy !== "user") { entry.title = title; entry.titledBy = "model"; } });
  }

  /** A fresh thread that starts from this thread's recent lines (for a member whose context is large). */
  async continueFresh(channelId: string, conversationId: string): Promise<string> {
    const channel = this.channel(channelId);
    const room = await this.room(channelId, conversationId);
    const lines = (await this.context(room, channel)).slice(-30);
    const thread = await this.threads.create(channel, lines);
    return thread.conversationId;
  }

  /** Stops the channel's round and any goal run, and drops its queue. */
  async stop(channelId: string, conversationId?: string): Promise<void> {
    const room = await this.room(channelId, conversationId);
    room.generation += 1;
    room.waiting = [];
    room.jobs = [];
    room.log.queue = [];
    for (const goal of room.log.goals) if (goal.status === "working") Object.assign(goal, { status: "stopped", endedAt: this.now() });
    if (room.working) this.row(room, "stopped", "Stopped. The queued messages were dropped.");
    else this.persist(room);
    await this.host.stop(room.conversationId);
  }

  /** A line a bot posted here from another channel. */
  async postRow(channelId: string, text: string, botId: string, conversationId?: string): Promise<void> {
    this.row(await this.room(channelId, conversationId), "posted", text, botId);
  }

  async unqueue(channelId: string, id: string, conversationId?: string): Promise<void> {
    const room = await this.room(channelId, conversationId);
    room.log.queue = room.log.queue.filter((entry) => entry.id !== id);
    room.jobs = room.jobs.filter((job) => job.kind !== "user" || job.item.id !== id);
    this.persist(room);
  }

  async configure(channelId: string, change: Partial<RoomSettings>): Promise<RoomSettings> {
    const channel = this.channel(channelId);
    const settings = this.settings(channel);
    const turns = change.turns ?? settings.turns, timeoutMinutes = change.timeoutMinutes ?? settings.timeoutMinutes;
    if (!Number.isInteger(turns) || turns < 1 || turns > MAX_TURNS_PER_MEMBER) throw new Error("Turns per member must be from 1 to 5.");
    if (!Number.isInteger(timeoutMinutes) || timeoutMinutes < 5 || timeoutMinutes > 240) throw new Error("The turn time limit must be from 5 to 240 minutes.");
    let holds = settings.holds;
    if (change.holds !== undefined) {
      if (!Array.isArray(change.holds) || !change.holds.every((id) => typeof id === "string" && [channel.leadId, ...channel.memberIds].includes(id))) throw new Error("Hold members of this channel only.");
      holds = [...new Set(change.holds)];
    }
    const next: RoomSettings = { ...settings, turns, timeoutMinutes, holds };
    if (change.description !== undefined) {
      if (typeof change.description !== "string" || change.description.trim().length > MAX_DESCRIPTION) throw new Error(`A description is at most ${MAX_DESCRIPTION} characters.`);
      const description = change.description.replace(/\s+/g, " ").trim();
      if (description) next.description = description; else delete next.description;
    }
    await this.host.saveSettings(channelId, next);
    this.host.changed(channelId);
    return next;
  }

  /** Loads each channel with queued messages left from the last launch and drains them. */
  async resume(channelIds: string[]): Promise<void> {
    const rooms: Room[] = [];
    for (const id of channelIds) {
      const channel = this.host.roster().channels.find((entry) => entry.id === id);
      if (!channel) continue;
      for (const thread of await this.threads.list(channel)) rooms.push(await this.room(id, thread.conversationId));
    }
    for (const room of rooms) {
      const queue = room.log.queue;
      room.log.queue = [];
      if (!queue.length || room.working) continue;
      const merged: RoomQueued = { ...queue[0]!, text: queue.map((item) => item.text).join("\n\n"), count: queue.reduce((sum, item) => sum + item.count, 0) };
      room.log.queue = [merged];
      room.working = true;
      void this.drain(room, { kind: "user", item: merged });
    }
  }
}

/** "A", "A and B", "A, B and C". */
export function list(names: readonly string[]): string {
  return names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0] ?? "";
}

export type { Room };
