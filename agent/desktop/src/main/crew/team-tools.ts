import { crewAgentName, crewColors, type CrewBot, type CrewChannel, type CrewRoster, type DesktopModel } from "../../shared.js";
import { parseMentions } from "../../crew-mentions.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "../crew-features/types.js";
import type { RoomRunMeta } from "../../crew-rooms.js";
import type { RoomEngine } from "./rooms.js";
import { starterBots } from "../../renderer/crew/starters.js";
import { builtinTemplates } from "./templates.js";
import { PROFILE_FIELDS, applyProfileSettings, hasProfileField, profileSettings, proposedProfile } from "./profile-proposal.js";

const clip = (value: string, limit: number) => value.length > limit ? `${value.slice(0, limit - 1)}…` : value;
const describe = (bot: CrewBot) => `${bot.name} (id ${bot.id}, @${crewAgentName(bot)})${bot.role.trim() ? `: ${bot.role.trim()}` : ""}${bot.settings.blurb ? ` (${bot.settings.blurb})` : ""}, model ${bot.model}`;
const text = (value: unknown, label: string, limit: number) => {
  if (typeof value !== "string" || !value.trim() || value.length > limit) throw new Error(`${label} must be 1 to ${limit.toLocaleString()} characters.`);
  return value.trim();
};
/**
 * A thread's last finished turn: the ended run that started last (by start time where the log has
 * one, else the later in the log). A run still going, such as the lead's own turn asking from inside
 * the thread, is not its last turn.
 */
export function newestRun(runs: readonly RoomRunMeta[]): RoomRunMeta | undefined {
  return runs.filter((run) => run.ended !== undefined)
    .reduce<RoomRunMeta | undefined>((newest, run) => !newest || (run.startedAt ?? 0) >= (newest.startedAt ?? 0) ? run : newest, undefined);
}

function botByName(bots: readonly CrewBot[], value: unknown): CrewBot | undefined {
  if (typeof value !== "string") return undefined;
  const wanted = value.replace(/^@/, "").trim();
  return bots.find((bot) => bot.id === wanted || crewAgentName(bot) === crewAgentName({ name: wanted }));
}
/** The project folders the person already chose for a bot or a channel. */
export function knownProjectFolders(roster: CrewRoster): string[] {
  return [...new Set([...roster.bots.map((bot) => bot.settings.folder), ...roster.channels.map((channel) => channel.folder)]
    .flatMap((folder) => folder?.kind === "project" ? [folder.path] : []))];
}
/** A project folder a lead may give a new bot: only a known one, so a bot never points another at an arbitrary place on the disk. */
export function projectFolder(roster: CrewRoster, value: unknown): { kind: "project"; path: string } {
  const known = knownProjectFolders(roster);
  const wanted = typeof value === "string" ? value.trim().replace(/\/+$/, "") : "";
  const path = known.find((entry) => entry.replace(/\/+$/, "") === wanted);
  if (!path) throw new Error(known.length ? `Use a folder the person already gave a bot or channel: ${known.join(", ")}.` : "The person has given no bot or channel a project folder yet, so the new bot works in its own folder. Leave cwd out.");
  return { kind: "project", path };
}
/** What a model change takes away, as the catalog says: pictures as input and tool calls. Unknown is never a loss. */
export function capabilitiesLost(before: DesktopModel | undefined, after: DesktopModel | undefined): string[] {
  const lost: string[] = [];
  if (before?.vision === true && after?.vision === false) lost.push("cannot see pictures");
  if (before?.tools === true && after?.tools === false) lost.push("cannot use tools");
  return lost;
}
const members = (channel: CrewChannel, bots: readonly CrewBot[]) => [channel.leadId, ...channel.memberIds].flatMap((id) => bots.filter((bot) => bot.id === id));

/**
 * Tools for working as a team: who is on it, which models exist, threads in a channel (start, list,
 * rename, post, retry), handing work to members of this channel, and, for a channel's lead, making
 * channels and bots. Changes to another bot's profile or model go through the tool approval, which
 * is the user's review of the proposal.
 */
export function teamTools(plan: CrewRunPlan, ctx: CrewFeatureContext, engine: RoomEngine): CrewTool[] {
  const speaker = plan.speaker, channel = plan.channel;
  // Tools are made per run, so this counts channels created in this turn.
  const created = new Map<string, number>();
  const mentioned = (room: CrewChannel, value: string) =>
    parseMentions(value, members(room, ctx.roster().bots).map((bot) => ({ id: bot.id, name: bot.name, aliases: [crewAgentName(bot)] }))).botIds;
  const leads = () => ctx.roster().channels.some((entry) => entry.leadId === speaker.id);
  const general: CrewTool[] = [
    {
      name: "list_bots", readOnly: true, approval: "never",
      description: "Lists the user's bots: ids, names, roles, models and the channels each is in.",
      parameters: { type: "object", properties: {} },
      run: () => {
        const roster = ctx.roster();
        return roster.bots.map((bot) => {
          const rooms = roster.channels.filter((entry) => entry.leadId === bot.id || entry.memberIds.includes(bot.id)).map((entry) => entry.name);
          return `- ${describe(bot)}${rooms.length ? `; in ${rooms.join(", ")}` : ""}${bot.id === speaker.id ? " (you)" : ""}`;
        }).join("\n");
      },
    },
    // list_models (ids, names, what an alias serves now) is the threads feature's, offered on every run.
    {
      name: "propose_profile",
      description: "Proposes a new name, title, picture, working folder, notifications, spoken replies, role or personality for yourself or another bot. The user reviews the proposal; it applies when they allow it.",
      parameters: { type: "object", required: ["reason"], properties: {
        for_bot_id: { type: "string", description: "The bot's id or name; yourself when absent." },
        role: { type: "string" }, personality: { type: "string" }, ...PROFILE_FIELDS, reason: { type: "string" },
      } },
      run: async (args, call) => {
        const bot = args.for_bot_id === undefined ? speaker : botByName(ctx.roster().bots, args.for_bot_id);
        if (!bot) throw new Error("There is no bot by that name.");
        if (args.role === undefined && args.personality === undefined && !hasProfileField(args)) throw new Error("Propose a name, title, picture, folder, notifications, spoken replies, role or personality.");
        const before = bot.name;
        const settings = profileSettings(args);
        await ctx.saveBot(bot.id, await proposedProfile(ctx, call.plan, bot, args), { by: speaker.id, via: "tool" });
        await applyProfileSettings(bot, settings);
        return `${before}'s profile was updated.`;
      },
    },
    {
      name: "propose_model",
      description: "Proposes another model for yourself or another bot, with the exact id from list_models. The user reviews it; it applies when they allow it.",
      parameters: { type: "object", required: ["model_selection", "reason"], properties: {
        model_selection: { type: "string" }, reason: { type: "string" }, for_bot_id: { type: "string" },
      } },
      run: async (args) => {
        const bot = args.for_bot_id === undefined ? speaker : botByName(ctx.roster().bots, args.for_bot_id);
        if (!bot) throw new Error("There is no bot by that name.");
        const model = text(args.model_selection, "The model", 512);
        const lost = capabilitiesLost(ctx.model(bot.model), ctx.model(model));
        await ctx.saveBot(bot.id, { name: bot.name, role: bot.role, personality: bot.personality, model, color: bot.color }, { by: speaker.id, via: "tool" });
        return `${bot.name} now runs on ${model}.${lost.length ? ` Note: ${model} ${lost.join(" and ")}, which ${bot.model} could. Tell the person.` : ""}`;
      },
    },
  ];
  const leadTools: CrewTool[] = leads() ? [
    {
      name: "list_team_setup", readOnly: true, approval: "never",
      description: "For a channel's lead: the bots, the channels each is in, and their exact model ids, before you propose changes with propose_team_setup.",
      parameters: { type: "object", properties: {} },
      run: () => {
        const roster = ctx.roster();
        return [...roster.bots.map((bot) => `- ${describe(bot)}`), "", "Channels:",
          ...roster.channels.map((room) => `- ${room.name} (id ${room.id}), lead ${roster.bots.find((bot) => bot.id === room.leadId)?.name ?? "?"}, members ${room.memberIds.map((member) => roster.bots.find((bot) => bot.id === member)?.name ?? "?").join(", ")}`),
          // The folders create_bot's cwd may name: only ones the person already chose.
          ...(knownProjectFolders(roster).length ? ["", `Project folders: ${knownProjectFolders(roster).join(", ")}`] : [])].join("\n");
      },
    },
    {
      name: "list_team_library", readOnly: true, approval: "never",
      description: "For a channel's lead: ready-made bots you can add with create_bot or propose_team_setup, and the ready-made teams the user can install from Templates.",
      parameters: { type: "object", properties: {} },
      // GP-43: the bundled teams too, so a lead can point the user at one (Templates installs it after review).
      run: () => ["Bots:", ...starterBots.map((entry) => `- ${entry.name}, ${entry.role}: ${entry.personality}`), "", "Teams (the user installs one from + > Templates):",
        ...builtinTemplates.filter((entry) => entry.file.kind === "team").map((entry) => `- ${entry.file.name}: ${entry.file.description} (${entry.file.bots.map((bot) => bot.name).join(", ")})`)].join("\n"),
    },
    {
      name: "propose_team_setup",
      description: "For a channel's lead: ONE plan of changes the user asked for (at most 40 operations, at most 8 new bots): create bots, or change a bot's name, role, personality or model. The user reviews the whole plan; it applies when they allow it.",
      parameters: { type: "object", required: ["reason", "operations"], properties: {
        reason: { type: "string", maxLength: 500 },
        operations: { type: "array", maxItems: 40, items: { type: "object", required: ["op"], properties: {
          op: { type: "string", enum: ["create", "update"] }, bot: { type: "string", description: "For update: the bot's id or name." },
          name: { type: "string" }, role: { type: "string" }, personality: { type: "string" }, model: { type: "string" },
        } } },
      } },
      run: async (args) => {
        const operations = Array.isArray(args.operations) ? args.operations as Record<string, unknown>[] : [];
        if (!operations.length || operations.length > 40) throw new Error("Give 1 to 40 operations.");
        if (operations.filter((entry) => entry.op === "create").length > 8) throw new Error("A plan creates at most 8 bots.");
        const done: string[] = [];
        for (const entry of operations) {
          const roster = ctx.roster();
          if (entry.op === "create") {
            const made = await ctx.saveBot(null, { name: text(entry.name, "The name", 40), role: typeof entry.role === "string" ? entry.role.slice(0, 80) : "",
              personality: typeof entry.personality === "string" ? entry.personality.slice(0, 4000) : "", model: typeof entry.model === "string" && entry.model ? entry.model : speaker.model,
              color: crewColors[roster.bots.length % crewColors.length]! });
            done.push(`created ${made.name}`);
          } else if (entry.op === "update") {
            const target = botByName(roster.bots, entry.bot);
            if (!target) throw new Error(`There is no bot "${String(entry.bot)}". Nothing after ${done.length} operations was applied.`);
            await ctx.saveBot(target.id, { name: typeof entry.name === "string" && entry.name.trim() ? entry.name.trim() : target.name,
              role: typeof entry.role === "string" ? entry.role.slice(0, 80) : target.role, personality: typeof entry.personality === "string" ? entry.personality.slice(0, 4000) : target.personality,
              model: typeof entry.model === "string" && entry.model ? entry.model : target.model, color: target.color });
            done.push(`updated ${target.name}`);
          } else throw new Error("Each operation is create or update.");
        }
        return `Applied: ${done.join(", ")}.`;
      },
    },
    {
      name: "propose_bot_deletion",
      description: "For a channel's lead, only when the user explicitly asked: asks the user to delete one named bot. They confirm in the app.",
      parameters: { type: "object", required: ["bot", "reason"], properties: { bot: { type: "string" }, reason: { type: "string", maxLength: 500 } } },
      // The user confirms every deletion on its own card (Delete or Keep); no chat grant or level skips it.
      approval: "destructive",
      declined: (args) => `The user kept ${botByName(ctx.roster().bots, args.bot)?.name ?? String(args.bot)}.`,
      run: async (args) => {
        const target = botByName(ctx.roster().bots, args.bot);
        if (!target || target.id === speaker.id) throw new Error("Name another bot to delete.");
        await ctx.removeBot(target.id);
        // The window offers Undo for the few seconds before the bot's chats are deleted.
        ctx.emit("bot-deleted", { id: target.id, name: target.name });
        return `${target.name} was deleted. The user can undo it for a few seconds.`;
      },
    },
    {
      name: "create_bot",
      description: "For a channel's lead: adds a specialist bot to the user's crew now. The user sees it at once with Undo, and can remove it later. copy_from_bot_id starts it from another bot's role, instructions, model and settings; what you give replaces those.",
      parameters: { type: "object", required: ["name"], properties: {
        name: { type: "string" }, role: { type: "string" }, instructions: { type: "string", description: "Its personality and standing instructions." },
        model: { type: "string", description: "A model id from list_models; your own model when absent." },
        copy_from_bot_id: { type: "string", description: "A bot's id or name to copy from." },
        cwd: { type: "string", description: "A project folder it works in: one the person already gave a bot or channel (list_team_setup shows them). Its own private folder when absent." },
      } },
      run: async (args) => {
        const roster = ctx.roster();
        const source = args.copy_from_bot_id === undefined ? undefined : botByName(roster.bots, args.copy_from_bot_id);
        if (args.copy_from_bot_id !== undefined && !source) throw new Error("There is no bot by that name to copy from.");
        const index = roster.bots.length % crewColors.length;
        const given = (value: unknown, limit: number) => typeof value === "string" && value.trim() ? value.trim().slice(0, limit) : undefined;
        const role = given(args.role, 80) ?? source?.role;
        if (role === undefined) throw new Error("Give the new bot a role, or copy_from_bot_id.");
        const folder = args.cwd === undefined ? undefined : projectFolder(roster, args.cwd);
        const settings = source ? structuredClone(source.settings) : undefined;
        const bot = await ctx.saveBot(null, { name: text(args.name, "The name", 40), role,
          personality: given(args.instructions, 4000) ?? source?.personality ?? "",
          model: given(args.model, 512) ?? source?.model ?? speaker.model, color: crewColors[index]!,
          ...(settings || folder ? { settings: { ...settings, ...(folder ? { folder } : {}) } } : {}) }, { by: speaker.id, via: "tool" });
        // The window shows "Created <name>" with Undo, like the deletion card's toast.
        ctx.emit("bot-created", { id: bot.id, name: bot.name });
        return `Created ${bot.name} (id ${bot.id})${source ? `, copied from ${source.name}` : ""}. Add it to a channel with manage_room to work with it.`;
      },
    },
    {
      name: "manage_room",
      description: "For a channel's lead: creates a channel you lead (at most four per turn), or changes the members or shared instructions of a channel you lead.",
      parameters: { type: "object", required: ["action"], properties: {
        action: { type: "string", enum: ["create", "update"] }, room_id: { type: "string" }, name: { type: "string" },
        member_bot_ids: { type: "array", items: { type: "string" }, maxItems: 7 }, bulletin: { type: "string", description: "Instructions every member reads." },
      } },
      run: async (args) => {
        const roster = ctx.roster();
        const ids = Array.isArray(args.member_bot_ids) ? args.member_bot_ids.map((value) => botByName(roster.bots, value)?.id).filter((id): id is string => !!id) : undefined;
        if (args.action === "create") {
          if ((created.get(speaker.id) ?? 0) >= 4) throw new Error("You can create at most four channels per turn.");
          const room = await ctx.saveChannel(null, { name: text(args.name, "The channel name", 60), leadId: speaker.id, memberIds: ids ?? [],
            instructions: typeof args.bulletin === "string" ? args.bulletin.slice(0, 4000) : "" });
          created.set(speaker.id, (created.get(speaker.id) ?? 0) + 1);
          return `Created “${room.name}” (id ${room.id}).`;
        }
        const room = roster.channels.find((entry) => entry.id === args.room_id);
        if (!room || room.leadId !== speaker.id) throw new Error("You can change only channels you lead.");
        const updated = await ctx.saveChannel(room.id, { name: typeof args.name === "string" && args.name.trim() ? args.name.trim() : room.name, leadId: room.leadId,
          memberIds: ids ?? room.memberIds, instructions: typeof args.bulletin === "string" ? args.bulletin.slice(0, 4000) : room.instructions });
        return `Updated “${updated.name}”.`;
      },
    },
  ] : [];
  if (!channel) return [...general, ...leadTools];
  const here = channel;
  const thread = (value: unknown) => value === undefined ? plan.conversationId : typeof value === "string" ? value : "";
  const roomTools: CrewTool[] = [
    {
      name: "list_threads", readOnly: true, approval: "never",
      description: "Lists this channel's threads: ids, titles, open or closed, and the last line of each.",
      parameters: { type: "object", properties: {} },
      run: async () => {
        const threads = await engine.threads.list(here);
        return threads.map((entry) => `- ${entry.title || (entry.conversationId === here.conversationId ? "Main thread" : "Untitled")} (id ${entry.conversationId})${entry.closedAt ? ", closed" : ""}${entry.conversationId === plan.conversationId ? ", this thread" : ""}`).join("\n");
      },
    },
    {
      name: "start_thread", approval: "never",
      description: "Starts a new thread in this channel for a separate piece of work. Members you @mention in the text answer there.",
      parameters: { type: "object", required: ["text"], properties: { title: { type: "string" }, text: { type: "string" } } },
      run: async (args) => {
        const body = text(args.text, "The text", 4000);
        const made = await engine.threads.create(here);
        if (typeof args.title === "string" && args.title.trim()) await engine.threads.update(here, made.conversationId, (entry) => { entry.title = clip(args.title as string, 80); entry.titledBy = "model"; });
        await engine.postRow(here.id, `${speaker.name}: ${body}`, speaker.id, made.conversationId);
        const named = mentioned(here, body).filter((id) => id !== speaker.id);
        if (named.length) await engine.wake(here.id, named, speaker.id, body, made.conversationId);
        return `Started a thread (id ${made.conversationId}).${named.length ? " The members you mentioned answer there." : ""}`;
      },
    },
    {
      name: "rename_thread", approval: "never",
      description: "Renames a thread of this channel (this one when thread_id is absent). A title the user set is kept.",
      parameters: { type: "object", required: ["title"], properties: { thread_id: { type: "string" }, title: { type: "string" } } },
      run: async (args) => {
        const id = thread(args.thread_id);
        const current = await engine.threads.get(here, id);
        if (current.titledBy === "user") return "The user titled this thread; it keeps its title.";
        await engine.threads.update(here, id, (entry) => { entry.title = clip(text(args.title, "The title", 200), 80); entry.titledBy = "model"; });
        return "Renamed.";
      },
    },
    {
      name: "post_to_thread", approval: "never",
      description: "Posts a line into another thread of this channel. With wake, the members it @mentions answer there; otherwise they read it as information.",
      parameters: { type: "object", required: ["thread_id", "message"], properties: { thread_id: { type: "string" }, message: { type: "string" }, wake: { type: "boolean" } } },
      run: async (args) => {
        const id = thread(args.thread_id);
        await engine.threads.get(here, id);
        const body = text(args.message, "The message", 4000);
        await engine.postRow(here.id, `${speaker.name}: ${body}`, speaker.id, id);
        const named = args.wake === true ? mentioned(here, body).filter((bot) => bot !== speaker.id) : [];
        if (named.length) await engine.wake(here.id, named, speaker.id, body, id);
        return `Posted.${named.length ? " The members you mentioned answer there." : ""}`;
      },
    },
    {
      name: "retry_thread", approval: "never",
      description: "For the channel's lead: runs again the last turn of a thread that failed or stopped, with the same bot.",
      parameters: { type: "object", required: ["thread_id"], properties: { thread_id: { type: "string" } } },
      run: async (args) => {
        if (here.leadId !== speaker.id) throw new Error("Only the channel's lead can retry a thread.");
        const id = thread(args.thread_id);
        const last = newestRun(Object.values(await engine.runs(here.id, id)));
        if (!last || last.ended === "complete") throw new Error("That thread's last turn did not fail.");
        if ((retried.get(id) ?? 0) >= 2) throw new Error("This thread was retried twice already. Ask the user.");
        retried.set(id, (retried.get(id) ?? 0) + 1);
        await engine.wake(here.id, [last.botId], speaker.id, `Try your last turn again${last.brief ? `: ${last.brief}` : "."}`, id);
        return "Retrying it.";
      },
    },
    {
      name: "coordinate_bots",
      description: "Hands concrete work to 1 to 4 members of this channel. They answer in this thread after your turn, one at a time. Check progress with coordination_status.",
      parameters: { type: "object", required: ["assignments"], properties: {
        assignments: { type: "array", minItems: 1, maxItems: 4, items: { type: "object", required: ["bot", "task"], properties: { bot: { type: "string" }, task: { type: "string" } } } },
      } },
      run: async (args) => {
        const team = members(here, ctx.roster().bots);
        if (!Array.isArray(args.assignments) || !args.assignments.length || args.assignments.length > 4) throw new Error("Give 1 to 4 assignments.");
        const tasks: Record<string, string> = {};
        for (const entry of args.assignments as { bot?: unknown; task?: unknown }[]) {
          const bot = botByName(team, entry.bot);
          if (!bot || bot.id === speaker.id) throw new Error(`Couldn't reach ${String(entry.bot)}: hand work only to other members of this channel.`);
          tasks[bot.id] = text(entry.task, "A task", 4000);
        }
        const ids = Object.keys(tasks);
        await engine.wake(here.id, ids, speaker.id, Object.values(tasks).join("\n"), plan.conversationId, tasks);
        const names = ids.map((id) => team.find((bot) => bot.id === id)!.name);
        return `These run one at a time in this channel, not in parallel: ${names.map((name, index) => `${name} (${index + 1} of ${names.length}${index === 0 ? ", next" : ""})`).join(", ")}.`;
      },
    },
    {
      name: "coordination_status", readOnly: true, approval: "never",
      description: "Shows the work you handed out in this thread: waiting, working, done or failed, with each answer's start.",
      parameters: { type: "object", properties: {} },
      run: async () => {
        const bots = ctx.roster().bots;
        const name = (id: string) => bots.find((bot) => bot.id === id)?.name ?? "A bot";
        const runs = Object.values(await engine.runs(here.id, plan.conversationId)).filter((meta) => meta.origin === "post" && meta.fromId === speaker.id);
        const waiting = engine.pending(plan.conversationId).filter((entry) => entry.fromId === speaker.id);
        const lines = [
          ...runs.map((meta) => `- ${name(meta.botId)}: ${meta.ended === undefined ? "working" : meta.ended === "complete" ? "done" : `failed (${meta.ended})`}${meta.brief ? `, task: ${clip(meta.brief, 120)}` : ""}`),
          ...waiting.map((entry) => `- ${name(entry.botId)}: waiting its turn, task: ${clip(entry.task, 120)}`),
        ];
        return lines.join("\n") || "You have handed out no work in this thread.";
      },
    },
  ];
  return [...general, ...leadTools, ...roomTools];
}

/** Retries per thread, at most two. */
const retried = new Map<string, number>();
