import { homedir } from "node:os";
import { detectAiApps, importAiApps, type AppFindings, type ImportChoice, type ImportResult } from "../crew/ai-apps-import.js";
import type { Machine } from "../crew/ai-apps.js";
import type { PluginReview } from "../crew/plugins-read.js";
import { PluginService, type InstallChoice, type InstallOutcome, type InstalledPlugin, type PluginTarget } from "../crew/plugins.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

export type { AppFindings, ImportChoice, ImportResult, InstallChoice, InstallOutcome, InstalledPlugin, PluginReview, PluginTarget };
export type { AiApp } from "../crew/ai-apps.js";

/** What the renderer's plugin and import screens call (`crewFeature<PluginsApi>("plugins")`). */
export interface PluginsApi {
  list(): Promise<InstalledPlugin[]>;
  /** Asks for a plugin folder and reads it for review; null when the person cancels. */
  choose(target: PluginTarget): Promise<{ token: string; review: PluginReview } | null>;
  retarget(token: string, target: PluginTarget): Promise<{ token: string; review: PluginReview }>;
  install(token: string, choice: InstallChoice): Promise<InstallOutcome>;
  setEnabled(id: string, enabled: boolean): Promise<InstalledPlugin>;
  setSkill(id: string, name: string, on: boolean): Promise<InstalledPlugin>;
  remove(id: string): Promise<void>;
  /** Skills and MCP servers of other AI apps on this computer, by app. */
  aiApps(): Promise<AppFindings[]>;
  importAiApps(choice: ImportChoice): Promise<ImportResult>;
}

const services = new WeakMap<CrewFeatureContext, PluginService>();
const serviceFor = (ctx: CrewFeatureContext) => {
  let service = services.get(ctx);
  if (!service) services.set(ctx, service = new PluginService(ctx));
  return service;
};
const machine = (): Machine => ({ home: homedir(), platform: process.platform, env: process.env });
const importHost = (ctx: CrewFeatureContext) => ({
  appSkills: ctx.app.appSkills ?? (() => { throw new Error("This Crew host has no app skill library."); })(), connectors: () => ctx.app.connectors(),
  addCustomServer: (spec: Parameters<typeof ctx.app.addCustomServer>[0], options: { enabled: boolean }) => ctx.app.addCustomServer(spec, options),
});
const names = (value: unknown) => Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];

/**
 * Plugins and importing from other AI apps: an agent-plugin folder's skills and commands become
 * Crew skills (commands only a person runs), its MCP servers switched-off connectors; agents and
 * hooks are never added and nothing in the folder runs. Other AI apps' skills are copied into the
 * app's library and their MCP servers added switched off.
 */
export const plugins = defineCrewFeature<PluginsApi>({
  id: "plugins",
  title: "Plugins",
  handlers: {
    list: (ctx) => serviceFor(ctx).list(),
    choose: async (ctx, target) => {
      const service = serviceFor(ctx);
      const checked = service.checkedTarget(target);
      const folder = await ctx.app.dialogs.open({ title: "Choose a plugin folder", folder: true });
      return folder === null ? null : service.open(folder, checked);
    },
    retarget: (ctx, token, target) => serviceFor(ctx).retarget(token, target),
    install: (ctx, token, choice) => serviceFor(ctx).install(token, choice),
    setEnabled: (ctx, id, enabled) => serviceFor(ctx).setEnabled(id, enabled),
    setSkill: (ctx, id, name, on) => serviceFor(ctx).setSkill(id, name, on),
    remove: (ctx, id) => serviceFor(ctx).remove(id),
    aiApps: (ctx) => detectAiApps(machine(), importHost(ctx)),
    importAiApps: (ctx, choice) => {
      const input = (choice ?? {}) as Record<string, unknown>;
      return importAiApps(machine(), importHost(ctx), { skills: names(input.skills), tools: names(input.tools) });
    },
  },
  async onRemoved(kind, record, ctx) {
    if (kind === "bot") await serviceFor(ctx).forgetBot(record.id);
  },
});
