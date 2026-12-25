import { catalogIds, SETUP_FILE_VERSION, SETUP_KIND, SETUP_LIMITS } from "./setup-file.js";
import { CREW_FILE_FORMAT } from "../crew/share-format.js";

/**
 * The prompts "Ask your AI" copies: the person pastes one into any assistant and pastes the answer
 * back. The answer is read by parseSetupText with trust "ai": strictly checked, never run, and it may
 * not add a command to run. Prompts are instructions to a model, so they stay in English (assistants
 * answer them in any language); the window's own words go through the locale system.
 */
const SHAPE = `{
  "format": "${CREW_FILE_FORMAT}",
  "version": ${SETUP_FILE_VERSION},
  "kind": "${SETUP_KIND}",
  "name": "My setup",
  "person": "Who I am, my role, my projects, how I like to work, in short plain sentences.",
  "instructions": "Standing instructions for every chat: tone, format, tools I use, things to avoid.",
  "bots": [
    {
      "name": "Researcher",
      "role": "One line, such as Market research",
      "personality": "How this assistant works and what it is for, in a few sentences.",
      "memory": { "main": "- One fact per line that this assistant should remember." }
    }
  ],
  "skills": [
    { "name": "weekly-report", "description": "When to use it, in one sentence.", "instructions": "The steps, in full." }
  ],
  "connectors": [ { "name": "github", "catalog": "github" } ]
}`;

const RULES = `Rules:
- Answer with ONE JSON object in a single \`\`\`json code block and nothing else.
- Use only the keys shown. Leave out any part you know nothing about.
- Never include passwords, API keys, tokens or other secrets.
- Bot names at most 40 characters; skill names are lowercase words joined by hyphens.
- "person" at most ${SETUP_LIMITS.person.toLocaleString("en-US")} characters, "instructions" at most ${SETUP_LIMITS.instructions.toLocaleString("en-US")}, at most ${SETUP_LIMITS.bots} bots.
- Connectors: only these "catalog" names, or an "https://" url; leave out any app not listed. No commands.
  ${[...catalogIds].sort().join(", ")}`;

/** For any assistant that knows the person: build a setup from what it knows. */
export const ABOUT_YOU_PROMPT = `I'm setting up a new AI assistant app and want to bring over what you know about me. Write my setup in the exact JSON shape below, using everything you know about me from our conversations and your memory: my role, my projects, my preferences, how I like answers written, and a few assistants ("bots") that would help me, each with what it should remember. Do not invent facts; leave out what you don't know.

${SHAPE}

${RULES}`;

/** For one bot in another bot app: write down its own setup. */
export function botPrompt(name: string): string {
  const safe = name.replace(/[^\p{L}\p{N} ._-]/gu, "").slice(0, 40) || "this bot";
  return `I'm moving you to another app and need a complete copy of your setup. Do not change, pause or delete anything. Write yourself, ${safe}, as the single bot in the exact JSON shape below: your name, a one-line role, your full standing instructions as "personality", everything in your memory as "memory" (main facts, plus "topics": [{"name", "text"}] for longer notes), and each of your skills with its complete text. Add "automations": [{"name", "bot": "${safe}", "instructions", "schedule": {"kind": "daily" | "weekdays" | "weekly" | "interval" | "cron", ...}}] for routines you run on a schedule.

${SHAPE}

${RULES}`;
}
