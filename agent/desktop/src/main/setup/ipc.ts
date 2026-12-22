import { homedir } from "node:os";
import { join } from "node:path";
import type { SetupTarget } from "./apply.js";
import type { OffSkills, StandingInstructions } from "./classic-stores.js";
import { SetupService } from "./service.js";
import { readProjectFolder } from "./sources/folder.js";
import { LOCAL_BOT_APPS, localBotAppSources, type LocalBotAppEntry } from "./sources/local-bot-apps.js";
import { toolSources } from "./sources/tools.js";
import type { Machine } from "./sources/source.js";
import type { ExportOptions, SetupBundle } from "./types.js";

/**
 * End-to-end tests describe a bot app of their own (hashes of neutral folder names), since the
 * registry's own entries match real apps' folders. Read only in a headless test window.
 */
function testBotApps(): LocalBotAppEntry[] {
  const value = process.env.EXP_CODE_DESKTOP_HEADLESS === "1" ? process.env.EXP_CODE_SETUP_TEST_BOT_APPS : undefined;
  if (!value) return [];
  try { return (JSON.parse(value) as LocalBotAppEntry[]).filter((entry) => typeof entry?.id === "string" && Array.isArray(entry.folders)); } catch { return []; }
}

type Handle = (channel: string, action: (...args: never[]) => unknown) => void;

/**
 * Registers the setup import and export (`desktop:setup-*`) for either variant; the classic app also
 * gets its "Your instructions" text and the on or off state of its shared skills.
 */
export function installSetup(options: {
  handle: Handle;
  variant: "classic" | "crew";
  userData: string;
  target: SetupTarget;
  collect(options: ExportOptions): Promise<SetupBundle>;
  isEmpty(): boolean;
  pickFile(): Promise<string | null>;
  pickFolder(): Promise<string | null>;
  pickSave(defaultName: string): Promise<string | null>;
  classic?: { instructions: StandingInstructions; offSkills: OffSkills };
}): SetupService {
  // Readers look in the home folder (tests run the app with a fake HOME) and honour the tools' own folder variables.
  const machine = (): Machine => ({ home: homedir(), platform: process.platform, env: process.env });
  const service = new SetupService({
    variant: options.variant, machine, readers: [...toolSources(), ...localBotAppSources([...LOCAL_BOT_APPS, ...testBotApps()])], target: options.target,
    readFolder: (path) => readProjectFolder(machine(), path), collect: options.collect,
    pickFile: options.pickFile, pickFolder: options.pickFolder, pickSave: options.pickSave,
    stateFile: join(options.userData, "setup.json"), isEmpty: options.isEmpty,
  });
  const { handle } = options;
  handle("desktop:setup-status", () => service.status());
  handle("desktop:setup-detect", () => service.detect());
  handle("desktop:setup-plan-detected", (id: string) => service.planDetected(id));
  handle("desktop:setup-plan-text", (text: string) => service.planText(text));
  handle("desktop:setup-plan-bytes", (name: string, bytes: Uint8Array) => service.planBytes(name, bytes));
  handle("desktop:setup-choose-file", () => service.chooseFile());
  handle("desktop:setup-choose-folder", () => service.chooseFolder());
  handle("desktop:setup-apply", (choices: Parameters<SetupService["apply"]>[0]) => service.apply(choices));
  handle("desktop:setup-prompt", (bot?: string) => service.prompt(bot));
  handle("desktop:setup-export", (exportOptions: ExportOptions) => service.exportSetup(exportOptions));
  handle("desktop:setup-finish", () => service.finishFirstRun());
  const classic = options.classic;
  if (classic) {
    handle("desktop:instructions", (value?: unknown) => value === undefined ? classic.instructions.read() : classic.instructions.write(value));
    handle("desktop:skills-off", async () => [...await classic.offSkills.list()].sort());
    handle("desktop:skill-on", (name: unknown, on: unknown) => classic.offSkills.set(name, on));
  }
  return service;
}
