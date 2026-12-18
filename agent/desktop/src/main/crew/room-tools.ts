import { crewAgentName, type CrewBot, type CrewChannel, type CrewRoster } from "../../shared.js";
import { parseMentions } from "../../crew-mentions.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "../crew-features/types.js";
import type { RoomEngine } from "./rooms.js";

/** Per-bot posting limits that stop bots from flooding channels or looping on each other. */
export class PostBudget {
  private posts: { from: string; to: string; text: string; at: number }[] = [];
  private brokenUntil = 0;
  private lastHuman = new Map<string, number>();
  constructor(private readonly now: () => number = Date.now) {}
  /** The user wrote in a channel: bots may post there again. */
  human(channelId: string): void { this.lastHuman.set(channelId, this.now()); }
  /** Why this post is refused, or null. A refusal is not counted. */
  check(from: string, to: string, text: string): string | null {
    const now = this.now();
    this.posts = this.posts.filter((post) => now - post.at < 300_000);
    if (now < this.brokenUntil) return "Posting between channels is paused for a few minutes because bots were passing messages in a loop.";
    const mine = this.posts.filter((post) => post.from === from);
    if (mine.some((post) => post.to === to && post.text === text && now - post.at < 60_000)) return "You posted the same message there less than a minute ago.";
    if (mine.filter((post) => now - post.at < 60_000).length >= 10) return "You can post at most 10 messages a minute.";
    const unanswered = this.posts.filter((post) => post.to === to && post.at > (this.lastHuman.get(to) ?? 0));
    if (unanswered.length >= 2) return "Two bot posts there are still waiting for the user. Ask the user instead of posting again.";
    // A ring: this bot's post closes a chain of posts that started from the channel it posts to.
    const recent = this.posts.filter((post) => now - post.at < 120_000);
    if (recent.length >= 2 && recent.some((post) => post.to === from) && recent.some((post) => post.from === to)) {
      this.brokenUntil = now + 300_000;
      return "Posting between channels is paused for a few minutes because bots were passing messages in a loop.";
    }
    return null;
  }
  record(from: string, to: string, text: string): void { this.posts.push({ from, to, text, at: this.now() }); }
}

const describe = (bot: CrewBot) => `${bot.name} (id ${bot.id}, @${crewAgentName(bot)})${bot.role.trim() ? `: ${bot.role.trim()}` : ""}`;
const inChannel = (channel: CrewChannel, botId: string) => channel.leadId === botId || channel.memberIds.includes(botId);
function membersOf(roster: CrewRoster, channel: CrewChannel): CrewBot[] {
  return [channel.leadId, ...channel.memberIds].flatMap((id) => roster.bots.filter((bot) => bot.id === id));
}

const PLAN_PAGES = 24, PAGE_BYTES = 4096;
const PAGE_NAME = /^[a-z0-9][a-z0-9-]{0,63}$/;
type Plan = Record<string, string>;

/** Tools a bot uses in a channel: list channels and teammates, post into another channel, keep a shared plan. */
export function roomTools(plan: CrewRunPlan, ctx: CrewFeatureContext, engine: RoomEngine, budget: PostBudget): CrewTool[] {
  if (!plan.channel) return [];
  const speaker = plan.speaker, here = plan.channel;
  const planFile = `plan-${here.id}.json`;
  return [
    {
      name: "list_rooms", readOnly: true, approval: "never",
      description: "Lists the channels (group chats) you belong to, with their members and ids.",
      parameters: { type: "object", properties: {} },
      run: () => {
        const roster = ctx.roster();
        const mine = roster.channels.filter((channel) => inChannel(channel, speaker.id));
        return mine.map((channel) => `${channel.name} (id ${channel.id})${channel.id === here.id ? ", this channel" : ""}\n${membersOf(roster, channel).map((bot) => `  - ${describe(bot)}`).join("\n")}`).join("\n") || "You are in no channels.";
      },
    },
    {
      name: "list_room_targets", readOnly: true, approval: "never",
      description: "Lists who you can reach: teammates in this channel (mention them with @Name in your reply) and other channels you can post to.",
      parameters: { type: "object", properties: {} },
      run: () => {
        const roster = ctx.roster();
        const teammates = membersOf(roster, here).filter((bot) => bot.id !== speaker.id);
        const rooms = roster.channels.filter((channel) => channel.id !== here.id && inChannel(channel, speaker.id));
        return [`Teammates here (write @Name in your reply to bring one in):`, ...teammates.map((bot) => `- ${describe(bot)}`),
          "", "Other channels you can post to with post_to_room:", ...(rooms.length ? rooms.map((channel) => `- ${channel.name} (id ${channel.id}), folder ${channel.folder.kind === "project" ? channel.folder.path : "its own"}`) : ["- none"])].join("\n");
      },
    },
    {
      name: "post_to_room", approval: "never",
      description: "Posts one message into another channel you belong to. Members you list in mention_ids (or @mention by name) answer there; nobody else is woken.",
      parameters: {
        type: "object", required: ["room_id", "text"],
        properties: {
          room_id: { type: "string", description: "The channel's id from list_rooms." },
          text: { type: "string", description: "The message, at most 4,000 characters." },
          mention_ids: { type: "array", items: { type: "string" }, maxItems: 20, description: "Bot ids in that channel to answer the message." },
        },
      },
      run: async (args) => {
        const roster = ctx.roster();
        const target = roster.channels.find((channel) => channel.id === args.room_id);
        if (!target || !inChannel(target, speaker.id)) throw new Error("You can post only to channels you belong to. Use list_rooms.");
        if (target.id === here.id) throw new Error("You are in this channel already: just reply here.");
        const text = typeof args.text === "string" ? args.text.trim() : "";
        if (!text || text.length > 4000) throw new Error("Write a message of 1 to 4,000 characters.");
        const listed = Array.isArray(args.mention_ids) ? args.mention_ids.filter((id): id is string => typeof id === "string").slice(0, 20) : [];
        const members = membersOf(roster, target);
        const named = parseMentions(text, members.map((bot) => ({ id: bot.id, name: bot.name, aliases: [crewAgentName(bot)] }))).botIds;
        const wake = [...new Set([...listed, ...named])].filter((id) => id !== speaker.id && members.some((bot) => bot.id === id));
        const refusal = budget.check(here.id, target.id, text);
        if (refusal) throw new Error(refusal);
        budget.record(here.id, target.id, text);
        await engine.postRow(target.id, `${speaker.name} (from ${here.name}): ${text}`, speaker.id);
        if (wake.length) await engine.wake(target.id, wake, speaker.id, text);
        const names = members.filter((bot) => wake.includes(bot.id)).map((bot) => bot.name);
        return `Posted in ${target.name}.${names.length ? ` ${names.join(", ")} will answer there, one at a time.` : ""}`;
      },
    },
    {
      name: "room_plan", approval: "never",
      description: "This channel's shared plan, in named pages every member can read and edit: list pages, read one, write (replace) one, or append to one.",
      parameters: {
        type: "object", required: ["action"],
        properties: {
          action: { type: "string", enum: ["list", "read", "write", "append"] },
          page: { type: "string", description: "Page name: lowercase letters, digits and hyphens, such as \"tasks\"." },
          text: { type: "string" },
        },
      },
      run: async (args) => {
        const pages = await ctx.readJson<Plan>(planFile, {});
        if (args.action === "list") return Object.keys(pages).length ? Object.entries(pages).map(([name, body]) => `- ${name} (${Buffer.byteLength(body)} bytes)`).join("\n") : "The plan has no pages yet.";
        const page = typeof args.page === "string" ? args.page : "";
        if (!PAGE_NAME.test(page)) throw new Error("Name the page with lowercase letters, digits and hyphens.");
        if (args.action === "read") return pages[page] ?? `There is no page "${page}".`;
        if (args.action !== "write" && args.action !== "append") throw new Error("Choose list, read, write or append.");
        const text = typeof args.text === "string" ? args.text : "";
        const body = args.action === "append" && pages[page] ? `${pages[page]}\n${text}` : text;
        if (Buffer.byteLength(body) > PAGE_BYTES) throw new Error(`A page holds at most ${PAGE_BYTES} bytes. Write a shorter page or start another.`);
        if (!(page in pages) && Object.keys(pages).length >= PLAN_PAGES) throw new Error(`The plan holds at most ${PLAN_PAGES} pages.`);
        await ctx.writeJson(planFile, { ...pages, [page]: body });
        return `Saved the page "${page}".`;
      },
    },
  ];
}
