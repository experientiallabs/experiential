import { randomUUID } from "node:crypto";
import { readFile, stat, writeFile } from "node:fs/promises";
import { basename } from "node:path";
import { readZip } from "../crew-features/files-docs.js";
import { writeTextAtomic } from "../crew-features/knowledge-io.js";
import { ABOUT_YOU_PROMPT, botPrompt } from "./ai-prompt.js";
import { applyBundle, type SetupTarget } from "./apply.js";
import { planOf } from "./plan.js";
import { isSetupFileError, parseSetupText, renderSetupFile, SETUP_MAX_BYTES, setupFileName } from "./setup-file.js";
import { accountExportBundle, ACCOUNT_EXPORT_MAX_BYTES } from "./sources/account-exports.js";
import type { Machine, SetupSourceReader } from "./sources/source.js";
import type { ApplyResult, DetectedSource, ExportOptions, ExportResult, PlanChoices, SetupBundle, SetupPlan } from "./types.js";

/** What the window calls, the same in classic (`window.desktop.setup`) and Crew (`crewFeature("setup")`). */
export interface SetupApi {
  /** Whether the first-run start screen should show (classic; Crew asks its own onboarding). */
  status(): Promise<{ firstRun: boolean; variant: "classic" | "crew" }>;
  detect(): Promise<DetectedSource[]>;
  planDetected(id: string): Promise<SetupPlan>;
  /** Pasted text: an assistant's answer or a setup file's text. */
  planText(text: string): Promise<SetupPlan>;
  /** A dropped file's bytes (setup file, `.json`, or a `.zip` account export). */
  planBytes(name: string, bytes: Uint8Array): Promise<SetupPlan>;
  /** Asks for a file; null when the person cancels. */
  chooseFile(): Promise<SetupPlan | null>;
  /** Asks for a project folder and reads its instruction files, rules, agents and skills; null when cancelled. */
  chooseFolder(): Promise<SetupPlan | null>;
  apply(choices: PlanChoices): Promise<ApplyResult>;
  /** The prompt to paste into an assistant: about the person, or for one bot of a bot app. */
  prompt(bot?: string): Promise<string>;
  /** Asks where to save, then writes everything (or one bot); null when cancelled. */
  exportSetup(options: ExportOptions): Promise<ExportResult | null>;
  finishFirstRun(): Promise<void>;
}

export interface SetupHostDeps {
  variant: "classic" | "crew";
  machine(): Machine;
  readers: readonly SetupSourceReader[];
  target: SetupTarget;
  /** A folder's setup (project instruction files, rules, agents, skills): folder.ts. */
  readFolder(path: string): Promise<SetupBundle>;
  /** Everything here as a bundle (the person, instructions, bots, memory, skills, connectors without values...). */
  collect(options: ExportOptions): Promise<SetupBundle>;
  pickFile(): Promise<string | null>;
  pickFolder(): Promise<string | null>;
  pickSave(defaultName: string): Promise<string | null>;
  /** The file that remembers the first run is done. */
  stateFile: string;
  /** Whether the profile is still empty (no conversations or bots yet). */
  isEmpty(): boolean;
}

const STAGED_MS = 60 * 60_000;
const DROP_MAX_BYTES = 64 * 1024 * 1024;

/** Turns any source into a review plan, keeps the bundle behind it for an hour, and applies the person's choices. */
export class SetupService implements SetupApi {
  private readonly staged = new Map<string, { at: number; bundle: SetupBundle }>();
  constructor(private readonly deps: SetupHostDeps) {}

  async status() {
    let done = false;
    try { done = (JSON.parse(await readFile(this.deps.stateFile, "utf8")) as { firstRunDone?: unknown }).firstRunDone === true; } catch { /* first start */ }
    return { firstRun: !done && this.deps.isEmpty(), variant: this.deps.variant };
  }

  async finishFirstRun(): Promise<void> { await writeTextAtomic(this.deps.stateFile, JSON.stringify({ firstRunDone: true })); }

  async detect(): Promise<DetectedSource[]> {
    const machine = this.deps.machine();
    const found = await Promise.all(this.deps.readers.map((reader) => reader.detect(machine).catch(() => null)));
    return found.filter((entry): entry is DetectedSource => entry !== null);
  }

  async planDetected(id: string): Promise<SetupPlan> {
    const reader = this.deps.readers.find((entry) => entry.id === id);
    if (!reader) throw new Error("This source is no longer on this computer.");
    const bundle = await reader.read(this.deps.machine());
    if (!bundle) throw new Error("This source is no longer on this computer.");
    return this.stage(bundle);
  }

  async planText(text: string): Promise<SetupPlan> {
    if (typeof text !== "string" || !text.trim()) throw new Error("Paste the answer first.");
    // Pasted text is an assistant's answer unless it is a whole setup file (frontmatter).
    const trust = text.trimStart().startsWith("---") ? "file" : "ai";
    return this.stage(parseSetupText(text, trust === "ai" ? { kind: "ai" } : { kind: "file", name: "" }, trust));
  }

  async planBytes(name: string, bytes: Uint8Array): Promise<SetupPlan> {
    if (typeof name !== "string" || !(bytes instanceof Uint8Array)) throw new Error("Drop a file to import.");
    if (bytes.byteLength > DROP_MAX_BYTES) throw new Error("This file is too large to drop. Use Choose file instead.");
    return this.stage(this.bundleOfFile(basename(name), Buffer.from(bytes)));
  }

  async chooseFile(): Promise<SetupPlan | null> {
    const path = await this.deps.pickFile();
    if (!path) return null;
    const size = (await stat(path)).size;
    if (size > ACCOUNT_EXPORT_MAX_BYTES) throw new Error("This file is too large to import.");
    return this.stage(this.bundleOfFile(basename(path), await readFile(path)));
  }

  async chooseFolder(): Promise<SetupPlan | null> {
    const path = await this.deps.pickFolder();
    return path ? this.stage(await this.deps.readFolder(path)) : null;
  }

  async apply(choices: PlanChoices): Promise<ApplyResult> {
    const entry = this.staged.get(choices?.token);
    if (!entry) throw new Error("This review expired. Start the import again.");
    this.staged.delete(choices.token);
    return applyBundle(entry.bundle, typeof choices.choices === "object" && choices.choices ? choices.choices : {}, this.deps.target);
  }

  async prompt(bot?: string): Promise<string> { return typeof bot === "string" && bot.trim() ? botPrompt(bot) : ABOUT_YOU_PROMPT; }

  async exportSetup(options: ExportOptions): Promise<ExportResult | null> {
    const bundle = await this.deps.collect({ memory: options?.memory !== false, ...(typeof options?.botId === "string" ? { botId: options.botId } : {}) });
    const name = options?.botId && bundle.bots[0] ? bundle.bots[0].name : "My setup";
    const path = await this.deps.pickSave(setupFileName(name));
    if (!path) return null;
    await writeFile(path, renderSetupFile(bundle, name), { mode: 0o600 });
    return { path, counts: { bots: bundle.bots.length, skills: bundle.skills.length, connectors: bundle.connectors.length, automations: bundle.automations.length,
      memory: bundle.bots.filter((bot) => bot.memory).length } };
  }

  private bundleOfFile(name: string, bytes: Buffer): SetupBundle {
    if (/\.zip$/i.test(name)) {
      let zip: ReturnType<typeof readZip>;
      try { zip = readZip(bytes); } catch { throw new Error(`${name} is not a readable zip archive.`); }
      return accountExportBundle(name, zip);
    }
    if (bytes.length > SETUP_MAX_BYTES) throw new Error("Setup files are at most 8 MB.");
    try { return parseSetupText(bytes.toString("utf8"), { kind: "file", name }, "file"); }
    catch (error) { throw isSetupFileError(error) ? error : new Error(`${name} could not be read.`); }
  }

  private async stage(bundle: SetupBundle): Promise<SetupPlan> {
    const now = Date.now();
    for (const [token, entry] of this.staged) if (now - entry.at > STAGED_MS) this.staged.delete(token);
    const token = randomUUID();
    this.staged.set(token, { at: now, bundle });
    return planOf(bundle, await this.deps.target.existing(), token);
  }
}
