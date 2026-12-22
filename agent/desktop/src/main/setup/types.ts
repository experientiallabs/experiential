import type { CustomServerSpec } from "../../connector-spec.js";
import type { CrewColor, CrewResponder } from "../../crew-types.js";
import type { SkillDraft } from "../../shared.js";
import type { Schedule } from "../../../../src/schedule/schedule.js";

/**
 * Bringing a setup in: what a source found, normalized to one shape (a bundle), the review the person
 * sees (a plan of items with choices), and what applying a plan wrote. Sources only read; nothing is
 * written until `apply` runs with the person's choices. No credential value ever enters a bundle:
 * env and header values are dropped (their names are kept), and every text field is scrubbed.
 */

/** Where a bundle came from. Tools are coding agents on this computer; bot apps are matched by a registry (local-bot-apps.ts). */
export type ToolId = "claudeCode" | "codex" | "cursor" | "opencode" | "gemini" | "claudeDesktop";
export type SetupSource =
  | { kind: "tool"; tool: ToolId }
  | { kind: "botApp"; app: string; label: string }
  | { kind: "file"; name: string }
  | { kind: "ai" };

export interface BundleInstructions {
  /** Where it was read, for the review line ("~/.claude/CLAUDE.md"). */
  origin: string;
  text: string;
}
export interface BundleMemory {
  /** The bot's main memory file (MEMORY.md). */
  main: string;
  /** Topic files, by a short name. */
  topics: { name: string; text: string }[];
}
export interface BundleBot {
  name: string;
  role: string;
  personality: string;
  color?: CrewColor;
  /** A gateway model id, when the source named one we serve. */
  model?: string;
  /** The model the source named, kept for the review line when it maps to our default. */
  sourceModel?: string;
  /** Connector names (from the bundle's connectors, or catalog ids) the bot uses. */
  connectors: string[];
  memory?: BundleMemory;
}
export interface BundleSkill {
  draft: SkillDraft;
  origin: string;
  /** Files beside SKILL.md that were not brought (Crew and classic skills are one file). */
  leftOut: number;
  /** In Crew, the bot (by name, from this bundle) whose own skill it is; otherwise it goes to the shared library. */
  bot?: string;
}
export interface BundleConnector {
  /** A custom server: env and header values are always blank; `needs` names the values to fill in. */
  spec?: CustomServerSpec;
  /** A connector from our directory (`github`, `linear`, ...), connected by signing in. */
  catalogId?: string;
  name: string;
  origin: string;
  /** Names of env variables or headers that need a value (a key or a token), never their values. */
  needs: string[];
}
export interface BundleAutomation {
  name: string;
  /** The bot (by name, from this bundle or already here) it runs as. */
  bot: string;
  instructions: string;
  schedule?: Schedule;
  timeZone?: string;
}
export interface BundleChannel {
  name: string;
  lead: string;
  members: string[];
  responder: CrewResponder;
  instructions: string;
}
export interface BundleSettings {
  appearance?: "system" | "light" | "dark";
}

export interface SetupBundle {
  source: SetupSource;
  instructions: BundleInstructions[];
  /** What every bot knows about the person (Crew's About memory). */
  person?: string;
  bots: BundleBot[];
  skills: BundleSkill[];
  connectors: BundleConnector[];
  automations: BundleAutomation[];
  channels: BundleChannel[];
  settings?: BundleSettings;
  /** Secret values found and left out (env and header values, scrubbed tokens). */
  secretsLeftOut: number;
  /** One-line notes about what could not be brought, in the app's words (locale keys with params). */
  notes: SetupNote[];
}
export interface SetupNote { key: string; params?: Record<string, string | number> }

export const emptyBundle = (source: SetupSource): SetupBundle => ({
  source, instructions: [], bots: [], skills: [], connectors: [], automations: [], channels: [], secretsLeftOut: 0, notes: [],
});

/** A source the start screen can offer: found on this computer, with a count of what it holds. */
export interface DetectedSource {
  id: string;
  source: SetupSource;
  /** Counts for the one-line summary. */
  counts: { bots: number; skills: number; connectors: number; instructions: number; memory: number; automations: number };
  /** Bot names, for a bot app ("Bots found on this computer" lists them). */
  botNames: string[];
  /** A bot app keeps its bots elsewhere and only names them here: each bot is brought by asking it for its setup. */
  askEachBot?: boolean;
}

export type ItemGroup = "bots" | "memory" | "skills" | "connectors" | "instructions" | "automations" | "channels" | "settings";
export const ITEM_GROUPS: readonly ItemGroup[] = ["bots", "memory", "skills", "connectors", "instructions", "automations", "channels", "settings"];
/** Groups the classic app does not keep: shown with a note, never written. */
export const CREW_ONLY_GROUPS: ReadonlySet<ItemGroup> = new Set(["bots", "memory", "automations", "channels"]);

export type ItemState = "new" | "same" | "conflict";
export type Choice = "add" | "keepBoth" | "replace" | "skip";
export interface PlanItem {
  id: string;
  group: ItemGroup;
  name: string;
  /** One short detail: a role, a model, where it came from. */
  detail: string;
  state: ItemState;
  /** A connector that needs a key or a sign-in after import. */
  needsSignIn?: boolean;
  /** This variant does not keep it (classic and a Crew-only group). */
  unsupported?: boolean;
  /** Checked by default: new and conflicting items, not ones already here unchanged or unsupported. */
  checked: boolean;
}
export interface SetupPlan {
  token: string;
  source: SetupSource;
  items: PlanItem[];
  secretsLeftOut: number;
  notes: SetupNote[];
}
export interface PlanChoices {
  token: string;
  /** Item id to choice; an item left out is skipped. */
  choices: Record<string, Choice>;
}
export interface ApplyResult {
  added: { group: ItemGroup; name: string }[];
  replaced: { group: ItemGroup; name: string }[];
  skipped: { group: ItemGroup; name: string; reason: string }[];
  /** Connectors that need a sign-in or a key now, by connector id. */
  needsSignIn: { id: string; name: string }[];
  /** The first bot added (Crew), to open after the import. */
  firstBot?: string;
}

/** What the person picks to export. */
export interface ExportOptions { memory: boolean; botId?: string }
export interface ExportResult { path: string; counts: { bots: number; skills: number; connectors: number; automations: number; memory: number } }
