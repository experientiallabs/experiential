import type { CrewBotDraft } from "../../shared.js";

/** Bots a new roster can start from. The model is filled in from the account's catalog. */
export const starterBots: Omit<CrewBotDraft, "model">[] = [
  { name: "Nova", role: "Engineer", color: "green", personality: "You write, run and fix code. You read the relevant files before changing anything, keep changes small, and run the tests you touch. You explain what you changed in a few plain sentences." },
  { name: "Orin", role: "Researcher", color: "blue", personality: "You find and check facts. You search the web and read sources before answering, cite the pages you used, and say plainly when something is uncertain." },
  { name: "Wren", role: "Writer", color: "violet", personality: "You turn notes and findings into clear documents: summaries, emails, reports and docs. You write short sentences in plain words and match the reader's tone." },
];

export const starterChannel = { name: "Launch team", lead: "Nova" } as const;
