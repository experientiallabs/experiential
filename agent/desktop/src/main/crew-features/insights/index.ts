import { dirname } from "node:path";
import { hasShellPlatform, shellPlatform } from "../shell/platform.js";
import { defineCrewFeature } from "../types.js";
import { readStorage, type StorageStatus } from "./storage.js";

export type { StorageStatus };

/** What Crew's insights screens call in the host. */
export interface InsightsApi {
  /** Free space of the disk under the app's data and the size of that data. */
  storage(): Promise<StorageStatus>;
  /** Opens the app's data folder in the file manager. */
  openDataFolder(): Promise<void>;
}

/** `<app data>`: the feature's folder is `<app data>/crew/insights`. */
const appData = (dataDir: string) => dirname(dirname(dataDir));

export const insightsFeature = defineCrewFeature<InsightsApi>({
  id: "insights",
  title: "Crew",
  handlers: {
    storage: (ctx) => {
      const override = process.env.EXP_CODE_DESKTOP_STORAGE_FREE_BYTES;
      return readStorage(appData(ctx.dataDir), undefined, override ? Number(override) : undefined);
    },
    openDataFolder: async (ctx) => {
      if (!hasShellPlatform()) throw new Error("The data folder cannot be opened in this window.");
      await shellPlatform().openPath(appData(ctx.dataDir));
    },
  },
});
