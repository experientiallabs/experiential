import { defineCrewFeature } from "./types.js";
import { gatewayChat } from "./gateway-chat.js";

/**
 * Two app-wide model choices (Settings, Bots and chat): the helper model for background work (titles,
 * routing a channel message, memory upkeep, learning skills, reading data), and a backup model a turn
 * moves to when its own model fails. Null means the built-in choice: the fast helper, and no backup.
 */
export interface AppModels {
  helper: string | null;
  backup: string | null;
  /** Model families left out of every model picker (the model a field uses always stays listed). */
  hiddenFamilies: string[];
}
const FILE = "app-models.json";
let current: AppModels = { helper: null, backup: null, hiddenFamilies: [] };

/** The helper model the person chose, or null. Background callers pass it as their preferred model. */
export const appHelperModel = (): string | null => current.helper;
/** The app-wide backup model, or null. A bot's own backups come first. */
export const appBackupModel = (): string | null => current.backup;

const modelId = (value: unknown): string | null => {
  if (value === null || value === undefined || value === "") return null;
  if (typeof value !== "string" || value.length > 512 || /[\s\p{Cc}]/u.test(value)) throw new Error("Choose one of your models.");
  return value;
};

const families = (value: unknown): string[] => {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value) || value.length > 100 || !value.every((family) => typeof family === "string" && /^[a-z0-9-]{1,40}$/.test(family))) throw new Error("Choose model families from the list.");
  return [...new Set(value as string[])];
};

export interface AppModelsApi {
  get(): Promise<AppModels>;
  set(change: Partial<AppModels>): Promise<AppModels>;
  /** One short call to the model through the gateway; resolves when it answers, throws its error otherwise. */
  test(model: string): Promise<void>;
}

export const appModels = defineCrewFeature<AppModelsApi>({
  id: "app-models",
  title: "Models",
  onReady: async (ctx) => {
    const saved = await ctx.readJson<Partial<AppModels>>(FILE, {});
    try { current = { helper: modelId(saved.helper), backup: modelId(saved.backup), hiddenFamilies: families(saved.hiddenFamilies) }; } catch { current = { helper: null, backup: null, hiddenFamilies: [] }; }
  },
  handlers: {
    get: () => current,
    set: async (ctx, change) => {
      const value = (change ?? {}) as Partial<AppModels>;
      const next = { helper: "helper" in value ? modelId(value.helper) : current.helper, backup: "backup" in value ? modelId(value.backup) : current.backup,
        hiddenFamilies: "hiddenFamilies" in value ? families(value.hiddenFamilies) : current.hiddenFamilies };
      await ctx.writeJson(FILE, next);
      current = next;
      return next;
    },
    test: async (ctx, model) => {
      const id = modelId(model);
      if (!id) throw new Error("Choose one of your models.");
      await gatewayChat(await ctx.gateway(), { model: id, messages: [{ role: "user", content: "Reply with the word OK." }], maxTokens: 8 });
    },
  },
});
