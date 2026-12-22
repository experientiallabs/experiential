import { join } from "node:path";
import type { BrowserWindow } from "electron";
import { dialog } from "electron";
import type { CustomServerSpec } from "../../connector-spec.js";
import type { CrewRosterStore } from "../crew.js";
import type { DesktopConnectors } from "../connectors.js";
import type { DesktopService } from "../service.js";
import { OffSkills, StandingInstructions } from "./classic-stores.js";
import { installSetup } from "./ipc.js";
import { classicTarget, collectClassic, collectCrew, crewTarget, type CommonDeps } from "./targets.js";

type Handle = Parameters<typeof installSetup>[0]["handle"];
type Appearance = "system" | "light" | "dark";

/** Wires the setup import and export into the app's main process, for the variant that is running. */
export function installSetupHost(options: {
  handle: Handle;
  variant: "classic" | "crew";
  userData: string;
  service: DesktopService;
  connectors: DesktopConnectors;
  crew: CrewRosterStore | null;
  window(): BrowserWindow | null;
  appearance(): Appearance;
  setAppearance(value: Appearance): Promise<unknown>;
  /** EXP_CODE_DESKTOP_ONBOARDING=off: never offer the first-run screen (tests). */
  onboardingOff: boolean;
}): void {
  const { service, connectors } = options;
  const common: CommonDeps = {
    skills: service.skills,
    connectors: {
      statuses: () => connectors.statuses(),
      addCustomServer: (spec, add) => connectors.addCustomServer(spec, add),
      updateCustomServer: (id: string, spec: CustomServerSpec) => connectors.updateCustomServer(id, spec),
      setEnabled: (id, enabled) => connectors.setEnabled(id, enabled),
    },
    models: () => service.knownModels(),
    appearance: options.appearance,
    setAppearance: options.setAppearance,
  };
  const parent = () => { const window = options.window(); return window && !window.isDestroyed() ? window : null; };
  const open = async (folder: boolean) => {
    const window = parent();
    if (!window) return null;
    const result = await dialog.showOpenDialog(window, folder ? { title: "Choose a project folder", properties: ["openDirectory"] }
      : { title: "Import a setup", properties: ["openFile"], filters: [{ name: "Setup or account export", extensions: ["md", "json", "zip", "txt"] }] });
    return result.canceled ? null : result.filePaths[0] ?? null;
  };
  const dialogs = {
    pickFile: () => open(false),
    pickFolder: () => open(true),
    pickSave: async (defaultName: string) => {
      const window = parent();
      if (!window) return null;
      const result = await dialog.showSaveDialog(window, { title: "Export your setup", defaultPath: defaultName, properties: ["createDirectory", "showOverwriteConfirmation"] });
      return result.canceled ? null : result.filePath ?? null;
    },
  };
  const crew = options.crew;
  if (options.variant === "crew" && crew) {
    const deps = {
      ...common,
      roster: () => crew.roster(),
      saveBot: (id: string | null, draft: Parameters<CrewRosterStore["saveBot"]>[1]) => crew.saveBot(id, draft),
      saveChannel: (id: string | null, draft: Parameters<CrewRosterStore["saveChannel"]>[1]) => crew.saveChannel(id, draft),
      setConnectors: (botId: string, ids: string[]) => crew.setConnectors(botId, ids),
      botConnectors: (bot: { conversationId: string }) => [...new Set((service.store.get(bot.conversationId).connectors ?? []).map((entry) => entry.id))],
    };
    // Crew's own onboarding decides when its first-run screen shows; this answers only for the classic app.
    installSetup({ handle: options.handle, variant: "crew", userData: options.userData, target: crewTarget(deps), collect: (opts) => collectCrew(deps, opts),
      isEmpty: () => false, ...dialogs });
    return;
  }
  const instructions = new StandingInstructions(join(options.userData, "instructions.md"));
  const offSkills = new OffSkills(join(options.userData, "skills-off.json"));
  service.standingInstructions = () => instructions.read();
  service.skills.excludeAppSkills(async () => offSkills.list());
  installSetup({ handle: options.handle, variant: "classic", userData: options.userData, target: classicTarget({ ...common, instructions, offSkills }),
    collect: () => collectClassic({ ...common, instructions }),
    isEmpty: () => !options.onboardingOff && service.store.savedConversations.length === 0, ...dialogs, classic: { instructions, offSkills } });
}
