import type { Department } from "../../../../crew-departments.js";
import { t } from "../../locales/use-locale.js";
import { api as departmentsApi, current as departmentsNow, departmentOf, message } from "../departments/store.js";
import { problemText, skillsApi, type Snapshot } from "./api.js";

/**
 * What the Finder's department rows do: move a bot into a department (or out of every department)
 * with an Undo that puts it back, and grant dropped skills to a department. A bot's own skill is
 * moved into the library first, since only library skills are granted.
 */
export function useDepartmentMoves(snapshot: Snapshot | null, say: (text: string, undo?: () => void) => void, reload: () => void) {
  const botName = (botId: string) => snapshot?.folders.find((folder) => folder.botId === botId)?.label ?? t("depts.finder.aBot");
  async function place(botId: string, to: Department | null): Promise<void> {
    if (to) await departmentsApi.moveBots(to.id, [botId]); else await departmentsApi.release([botId]);
  }
  return {
    moveBot(botId: string, to: Department | null) {
      const from = departmentOf(departmentsNow().list, botId) ?? null;
      if (!botId || (from?.id ?? null) === (to?.id ?? null)) return;
      void place(botId, to).then(() => {
        const name = botName(botId);
        say(to ? t("depts.finder.moved", { bot: name, department: to.name }) : t("depts.finder.released", { bot: name }),
          () => void place(botId, from).catch((error) => say(message(error))));
        reload();
      }, (error) => say(message(error)));
    },
    grantSkills(keys: string[], to: Department) {
      void (async () => {
        const names: string[] = [];
        for (const key of keys) {
          const name = key.slice(key.lastIndexOf("/") + 1);
          if (!key.startsWith("library/")) await skillsApi.transfer([key], "library", "move");
          await skillsApi.setGrant(to.id, name, true);
          names.push(name);
        }
        say(names.length === 1 ? t("depts.finder.granted", { skill: names[0]!, department: to.name }) : t("depts.finder.grantedMany", { count: names.length, department: to.name }),
          () => void Promise.all(names.map((name) => skillsApi.setGrant(to.id, name, false))).then(reload, (error) => say(problemText(error))));
        reload();
      })().catch((error) => say(problemText(error)));
    },
  };
}
