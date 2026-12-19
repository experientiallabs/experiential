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

/** Translates one of the classic copy keys (`classic.home.*`); the renderer passes its locale's `t`. */
export type HomeWords = (key: string, vars?: Record<string, string | number>) => string;

/** The greeting for the viewer's local hour, with and without a name. */
export function greeting(hour: number, name: string | null, t: HomeWords): string {
  const part = hour >= 5 && hour < 12 ? "morning" : hour >= 12 && hour < 18 ? "afternoon" : hour >= 18 && hour < 23 ? "evening" : "late";
  return name ? t(`classic.home.hello.${part}Named`, { name }) : t(`classic.home.hello.${part}`);
}

const DEFAULT_BRANCHES = new Set(["main", "master", "trunk", "develop", "dev"]);
const shortTitle = (value: string) => value.length > 48 ? `${value.slice(0, 47).trimEnd()}\u2026` : value;
const pickUp = (thread: RecentConversation, t: HomeWords): Starter => ({ label: t("classic.home.pickUp", { title: shortTitle(thread.title) }), conversationId: thread.id });
const starter = (t: HomeWords, key: string, vars: Record<string, string | number> = {}): Starter =>
  ({ label: t(`classic.home.${key}.label`, vars), prompt: t(`classic.home.${key}.prompt`, vars) });

const projectFallbacks = (name: string, t: HomeWords): Starter[] => ["explain", "bug", "review", "build"].map((key) => starter(t, key, { name }));
const chatFallbacks = (t: HomeWords): Starter[] => ["rename", "csv", "slides", "code"].map((key) => starter(t, key));

/**
 * The starters a project's facts suggest, most specific first: its uncommitted changes (or the
 * feature branch it is on), its tests, the latest conversation there, a missing README. Empty when
 * the facts say nothing particular.
 */
export function factStarters(facts: HomeFacts, t: HomeWords): Starter[] {
  const project = facts.project;
  if (!project) return [];
  const starters: Starter[] = [];
  if (project.changes) {
    const vars = { count: project.changes, ...(project.branch ? { branch: project.branch } : {}) };
    const on = project.branch ? "OnBranch" : "";
    starters.push({ label: t(`classic.home.changesReview.label${on}`, vars), prompt: t(`classic.home.changesReview.prompt${on}`, vars) });
  } else if (project.branch && !DEFAULT_BRANCHES.has(project.branch)) {
    starters.push(starter(t, "branch", { branch: project.branch }));
  }
  if (project.tests) starters.push(starter(t, "tests", { command: project.tests }));
  else if (project.code) starters.push(starter(t, "setupTests", { name: project.name }));
  const recent = facts.recent[0];
  if (recent) starters.push(pickUp(recent, t));
  if (!project.readme) starters.push(starter(t, "readme", { name: project.name }));
  return starters;
}

/**
 * The headline, one muted line, and three or four specific starters. Starters come from the facts
 * first (uncommitted changes, the test command, a recent conversation, a missing README) and fill
 * with general ones only where facts are missing.
 */
export function homeCopy(facts: HomeFacts, now: Date, t: HomeWords, options: { temporary?: boolean } = {}): HomeCopy {
  const project = facts.project;
  const hello = greeting(now.getHours(), facts.firstName, t);
  if (!project) {
    const starters: Starter[] = facts.recent.slice(0, 2).map((thread) => pickUp(thread, t));
    for (const fallback of chatFallbacks(t)) if (starters.length < 4) starters.push(fallback);
    return {
      headline: t("classic.home.chatHeadline", { hello }),
      subline: options.temporary ? t("classic.home.chatTemporary") : t("classic.home.chatNew"),
      starters,
    };
  }
  const starters = factStarters(facts, t);
  for (const fallback of projectFallbacks(project.name, t)) if (starters.length < 4) starters.push(fallback);
  const detail = [project.branch, project.changes ? t("classic.home.changes", { count: project.changes }) : project.changes === 0 && project.branch ? t("classic.home.clean") : null].filter(Boolean);
  return {
    headline: t("classic.home.projectHeadline", { hello, name: project.name }),
    subline: detail.length ? detail.join(" \u00b7 ") : t("classic.home.projectSubline"),
    starters: starters.slice(0, 4),
  };
}
