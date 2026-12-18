/**
 * N-1020: example asks a ready-made bot carries ("Try asking"). A bot stores only which set it
 * has (`extensions.starters.set`); the asks themselves are locale text, so they follow the window's
 * language. Today only the general helper carries a set.
 */
export const STARTERS_FEATURE = "starters";
export const STARTER_SETS = ["helper"] as const;
export type StarterSet = typeof STARTER_SETS[number];
/** How many asks each set has: locale keys `rosterCross.ask.<set>.<n>`, from 1. */
export const STARTER_ASKS = 3;
export interface StartersExtension { set: StarterSet }
export interface StartersApi { setStarters(botId: string, set: StarterSet | null): Promise<void> }
export const isStarterSet = (value: unknown): value is StarterSet => (STARTER_SETS as readonly unknown[]).includes(value);
