import { shell } from "electron";
import { defineCrewFeature } from "./types.js";

const REPOSITORY = "https://github.com/experientiallabs/experiential";

/**
 * The only pages Help opens outside the app. The window names one of these kinds, never a URL, so a
 * page cannot be made to open anything else.
 */
export const HELP_LINKS = {
  docs: `${REPOSITORY}/blob/main/docs/reference/exp-code-desktop.md`,
  feedback: `${REPOSITORY}/issues/new?${new URLSearchParams({ title: "Exp Desktop Crew: " }).toString()}`,
  releases: `${REPOSITORY}/releases?q=exp-code-desktop&expanded=true`,
  license: `${REPOSITORY}/blob/main/LICENSE`,
} as const;
export type HelpLink = keyof typeof HELP_LINKS;

/** The address of one Help link, or an error for anything else. */
export function helpLinkUrl(kind: unknown): string {
  if (typeof kind !== "string" || !Object.hasOwn(HELP_LINKS, kind)) throw new Error("That help page does not exist.");
  return HELP_LINKS[kind as HelpLink];
}

/** What the window calls: open one Help page in the person's browser. */
export interface HelpApi {
  open(kind: HelpLink): Promise<void>;
}

/** Help's outside pages: the docs, a feedback form, release notes and the license. */
export const help = defineCrewFeature<HelpApi>({
  id: "help",
  title: "Help",
  handlers: {
    open: async (_ctx, kind) => { await shell.openExternal(helpLinkUrl(kind)); },
  },
});
