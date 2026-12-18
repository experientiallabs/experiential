import { isStarterSet, STARTERS_FEATURE, type StartersApi, type StartersExtension } from "../../crew-starters.js";
import { defineCrewFeature } from "./types.js";

/** N-1020: which example asks a bot carries; the Activity tab's "Try asking" card reads it. */
export const starters = defineCrewFeature<StartersApi>({
  id: STARTERS_FEATURE,
  title: "Try asking",
  handlers: {
    setStarters: async (ctx, botId, set) => {
      if (typeof botId !== "string" || !ctx.roster().bots.some((bot) => bot.id === botId)) throw new Error("This bot no longer exists.");
      if (set !== null && !isStarterSet(set)) throw new Error("Unknown set of example asks.");
      await ctx.setExtension({ kind: "bot", id: botId }, set === null ? undefined : { set } satisfies StartersExtension);
    },
  },
});
