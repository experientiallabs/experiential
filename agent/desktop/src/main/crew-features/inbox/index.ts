import { defineCrewFeature, type CrewFeatureContext } from "../types.js";
import { UnseenRuns } from "./unseen.js";

/** What Crew's notifications drawer and unread divider call in the host. */
export interface InboxApi {
  /** The window now shows this conversation (null: none). Returns its first unseen run id, if any. */
  view(conversationId: string | null): Promise<string | null>;
}

const UNSEEN = "unseen.json";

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
