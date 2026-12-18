import { defineCrewFeature, type CrewFeatureContext } from "../types.js";
import { tourDisabled, tourStateOf, UnseenRuns, type TourState } from "./unseen.js";

export type { TourState };

/** What Crew's notifications drawer, unread divider and guided tour call in the host. */
export interface InboxApi {
  /** The window now shows this conversation (null: none). Returns its first unseen run id, if any. */
  view(conversationId: string | null): Promise<string | null>;
  tour(): Promise<TourState>;
  /** The person finished or skipped the tour. */
  finishTour(): Promise<void>;
  /** The first-conversation hint for this bot was shown. */
  hinted(botId: string): Promise<void>;
}

const UNSEEN = "unseen.json";
const TOUR = "tour.json";

let unseen: Promise<UnseenRuns> | null = null;
/** Writes go one after another, so a later state never loses to an earlier one. */
let writing: Promise<void> = Promise.resolve();

function tracker(ctx: CrewFeatureContext): Promise<UnseenRuns> {
  return unseen ??= ctx.readJson<unknown>(UNSEEN, {}).then((saved) => new UnseenRuns(saved), () => new UnseenRuns());
}
function save(ctx: CrewFeatureContext, file: string, value: unknown): Promise<void> {
  writing = writing.then(() => ctx.writeJson(file, value)).catch(() => {});
  return writing;
}
async function tourState(ctx: CrewFeatureContext): Promise<TourState> {
  return tourStateOf(await ctx.readJson<unknown>(TOUR, {}), tourDisabled(process.env));
}

export const inboxFeature = defineCrewFeature<InboxApi>({
  id: "inbox",
  title: "Crew",
  handlers: {
    view: async (ctx, conversationId) => {
      if (conversationId !== null && (typeof conversationId !== "string" || conversationId.length > 200)) throw new Error("Choose a conversation.");
      const runs = await tracker(ctx);
      const { first, changed } = runs.show(conversationId);
      if (changed) await save(ctx, UNSEEN, runs.snapshot());
      return first;
    },
    tour: (ctx) => tourState(ctx),
    finishTour: async (ctx) => {
      const state = await tourState(ctx);
      await save(ctx, TOUR, { done: true, hinted: state.hinted });
    },
    hinted: async (ctx, botId) => {
      if (typeof botId !== "string" || !botId || botId.length > 200) throw new Error("Choose a bot.");
      const state = await tourState(ctx);
      if (state.hinted.includes(botId)) return;
      await save(ctx, TOUR, { done: state.done, hinted: [...state.hinted, botId] });
    },
  },
  onRunEnd: async (run, ctx) => {
    const runs = await tracker(ctx);
    if (runs.ended(run.conversationId, run.runId)) await save(ctx, UNSEEN, runs.snapshot());
  },
  onConversationDeleted: async (conversationId, ctx) => {
    const runs = await tracker(ctx);
    if (runs.forget(conversationId)) await save(ctx, UNSEEN, runs.snapshot());
  },
});

/** For tests: forgets the loaded state. */
export function resetInboxForTests(): void {
  unseen = null;
  writing = Promise.resolve();
}
