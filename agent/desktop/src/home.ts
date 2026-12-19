/**
 * The empty conversation screen's words, from cheap local facts the main process gathers
 * (`desktop:home-facts`): who is signed in, the project folder's git branch and uncommitted changes,
 * its test command and README, and recent conversations. Pure, so both app variants and the tests
 * share it.
 */

export interface ProjectFacts {
  /** The folder's name. */
  name: string;
  /** The checked-out branch, or null when it is not a git repository or HEAD is detached. */
  branch: string | null;
  /** Uncommitted changes (`git status` entries), or null when git could not tell in time. */
  changes: number | null;
  /** The command that runs the tests (`npm test`, `pytest`, `make test`), or null when none is set up. */
  tests: string | null;
  /** A package manifest is present (package.json, pyproject.toml, Cargo.toml, go.mod), so it is code. */
  code: boolean;
  readme: boolean;
}
export interface RecentConversation { id: string; title: string }
export interface HomeFacts {
  firstName: string | null;
  /** The project folder's facts, or null for a chat in a temporary folder. */
  project: ProjectFacts | null;
  /** Recent conversations in the same project (or recent chats), newest first. */
  recent: RecentConversation[];
}
/** A starter fills the message box, or opens a recent conversation. */
export type Starter = { label: string; prompt: string } | { label: string; conversationId: string };
export interface HomeCopy { headline: string; subline: string | null; starters: Starter[] }

const ROLE_WORDS = new Set(["admin", "billing", "contact", "dev", "developer", "engineering", "hello", "help", "hi", "hr", "info", "mail", "me", "noreply", "office", "ops",
  "sales", "security", "support", "team", "test", "user", "work", "jobs", "careers", "accounts", "finance", "founders", "founder", "hey", "inbox", "legal", "marketing", "press", "root"]);
// Two leading consonants that start English names (Bryce, Chloe, Stella); others read as an initial plus a surname ("jsmith").
const ONSETS = new Set(["bl", "br", "ch", "cl", "cr", "dr", "fl", "fr", "gl", "gr", "kl", "kr", "ph", "pl", "pr", "sc", "sh", "sk", "sl", "sm", "sn", "sp", "st", "sw", "th", "tr", "tw", "wh", "wr", "zh"]);
const VOWEL = /[aeiouy]/;
const title = (word: string) => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase();

/** A token that reads as a given name, not a role mailbox or an initial with a surname. */
function nameLike(token: string): boolean {
  if (!/^[a-z]{2,12}$/i.test(token)) return false;
  const lower = token.toLowerCase();
  if (ROLE_WORDS.has(lower) || !VOWEL.test(lower.slice(0, 4))) return false;
  return VOWEL.test(lower[0]!) || VOWEL.test(lower[1]!) || ONSETS.has(lower.slice(0, 2));
}

/**
 * A first name from a sign-in email, only when the address clearly carries one: `ada.lovelace@`,
 * `ada_lovelace@`, or a single name-like word (`silen@`). Never from role mailboxes (`hello@`),
 * digits (`ada1987@`) or an initial and surname (`jsmith@`); then null, and the screen uses no name.
 */
export function firstNameFromEmail(email: string | null | undefined): string | null {
  const local = email?.trim().split("@")[0]?.split("+")[0] ?? "";
  if (!local || !email!.includes("@")) return null;
  const parts = local.split(/[._-]/);
  if (parts.length > 3 || parts.some((part) => !part)) return null;
  const first = parts[0]!;
  if (parts.length === 1) return nameLike(first) && first.length >= 3 ? title(first) : null;
  return nameLike(first) && parts.slice(1).every((part) => /^[a-z]{2,20}$/i.test(part)) ? title(first) : null;
}

/** The name the user told the bots ("About you" memory: "My name is Ada", "Goes by Ada"), or null. */
export function firstNameFromAbout(text: string | null | undefined): string | null {
  if (!text) return null;
  const match = /\b(?:my name is|name is|name's|name:|goes by|prefers to be called|call (?:me|them|him|her))\s+([\p{Lu}][\p{L}'-]{1,30})/u.exec(text)
    ?? /\b(?:My name is|Name is|Goes by)\s+([\p{L}][\p{L}'-]{1,30})/iu.exec(text);
  return match ? title(match[1]!) : null;
}

/** The greeting word for the viewer's local hour, with and without a name. */
export function greeting(hour: number, name: string | null): string {
  const [named, plain] = hour >= 5 && hour < 12 ? ["Morning", "Good morning"] : hour >= 12 && hour < 18 ? ["Afternoon", "Good afternoon"]
    : hour >= 18 && hour < 23 ? ["Evening", "Good evening"] : ["Working late", "Working late"];
  return name ? `${named}, ${name}` : plain;
}

const DEFAULT_BRANCHES = new Set(["main", "master", "trunk", "develop", "dev"]);
const quoteTitle = (value: string) => `\u201c${value.length > 48 ? `${value.slice(0, 47).trimEnd()}\u2026` : value}\u201d`;
const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? "" : "s"}`;

const PROJECT_FALLBACKS = (name: string): Starter[] => [
  { label: `Explain how ${name} is organized`, prompt: `Explain how ${name} is organized: the main parts, how they connect, and where to start reading.` },
  { label: "Find and fix a bug", prompt: "Look through this project for a likely bug, explain it, and fix it." },
  { label: "Review recent changes for bugs", prompt: "Review the most recent commits in this project for bugs and risky changes." },
  { label: "Help me build something new", prompt: "Help me build something new in this project. Ask me what I have in mind." },
];
const CHAT_FALLBACKS: Starter[] = [
  { label: "Write a script that renames files in a folder", prompt: "Write a script that renames files in a folder." },
  { label: "Analyze a CSV and chart what stands out", prompt: "Analyze a CSV and chart what stands out." },
  { label: "Turn my notes into a slide deck", prompt: "Turn my notes into a slide deck." },
  { label: "Explain a piece of code I paste", prompt: "Explain a piece of code I paste." },
];

/**
 * The starters a project's facts suggest, most specific first: its uncommitted changes (or the
 * feature branch it is on), its tests, the latest conversation there, a missing README. Empty when
 * the facts say nothing particular.
 */
export function factStarters(facts: HomeFacts): Starter[] {
  const project = facts.project;
  if (!project) return [];
  const starters: Starter[] = [];
  const onBranch = project.branch ? ` on ${project.branch}` : "";
  if (project.changes) {
    starters.push({ label: `Review your ${plural(project.changes, "uncommitted change")}${onBranch}`,
      prompt: `Review my ${plural(project.changes, "uncommitted change")}${onBranch} for bugs, leftovers and anything unfinished, then tell me what to fix before committing.` });
  } else if (project.branch && !DEFAULT_BRANCHES.has(project.branch)) {
    starters.push({ label: `Summarize what ${project.branch} changes`, prompt: `Summarize what the ${project.branch} branch changes compared to the main branch, and flag anything risky.` });
  }
  if (project.tests) starters.push({ label: "Run the test suite and fix what fails", prompt: `Run the test suite (\`${project.tests}\`) and fix what fails.` });
  else if (project.code) starters.push({ label: `Set up tests for ${project.name}`, prompt: `${project.name} has no test command yet. Set up a test suite that fits it and add tests for the most important code.` });
  const recent = facts.recent[0];
  if (recent) starters.push({ label: `Pick up ${quoteTitle(recent.title)}`, conversationId: recent.id });
  if (!project.readme) starters.push({ label: `Write a README for ${project.name}`, prompt: `Write a README for ${project.name}: what it does, how to set it up and run it, and how it is organized.` });
  return starters;
}

/**
 * The headline, one muted line, and three or four specific starters. Starters come from the facts
 * first (uncommitted changes, the test command, a recent conversation, a missing README) and fill
 * with general ones only where facts are missing.
 */
export function homeCopy(facts: HomeFacts, now: Date, options: { temporary?: boolean } = {}): HomeCopy {
  const name = facts.firstName;
  const project = facts.project;
  const hello = greeting(now.getHours(), name);
  if (!project) {
    const starters: Starter[] = facts.recent.slice(0, 2).map((thread) => ({ label: `Pick up ${quoteTitle(thread.title)}`, conversationId: thread.id }));
    for (const starter of CHAT_FALLBACKS) if (starters.length < 4) starters.push(starter);
    return {
      headline: `${hello}. What are we working on?`,
      subline: options.temporary ? "This chat keeps its files in a temporary folder. Save the ones you want to keep." : "Starts in a temporary folder. Add a project to work with its files.",
      starters,
    };
  }
  const starters = factStarters(facts);
  for (const starter of PROJECT_FALLBACKS(project.name)) if (starters.length < 4) starters.push(starter);
  const detail = [project.branch, project.changes ? `${plural(project.changes, "uncommitted change")}` : project.changes === 0 && project.branch ? "clean" : null].filter(Boolean);
  return {
    headline: `${hello}. What's next for ${project.name}?`,
    subline: detail.length ? detail.join(" \u00b7 ") : "exp-code works directly in this folder.",
    starters: starters.slice(0, 4),
  };
}
