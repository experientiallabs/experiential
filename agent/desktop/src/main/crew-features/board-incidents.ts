import { dirname } from "node:path";
import type { Department } from "../../crew-departments.js";
import type { CrewRoster } from "../../shared.js";
import { translate } from "../../renderer/crew/locales/index.js";
import type { Problem } from "./board-problems.js";
import { readDepartmentsFile } from "./departments.js";
import { notifyCrew, runningShell } from "./shell/index.js";
import type { CrewNotice } from "./shell/notifications.js";
import type { CrewFeatureContext } from "./types.js";

/**
 * "{who} hit a problem": the person hears of a problem the board raised, unless another notice
 * already told them or a Chief of Staff handles it.
 *
 * Only `stalled` and `start` problems notify. A `failed` problem is a run that ended with an error
 * or at its limit: the shell already notifies every such run end ("... ran into a problem"), and a
 * failed routine is notified by the automations package, so a second notice would repeat it. A
 * stalled run is still running (no run-end notice), and nothing else notifies a start that never
 * began.
 *
 * A bot under a Chief (in a department whose Chief is another bot) reports to its Chief instead;
 * the Chief's own problems, and those of bots with no Chief, reach the person.
 */
export const NOTIFIED_KINDS: ReadonlySet<Problem["kind"]> = new Set(["stalled", "start"]);

/** The notice for a problem, or null when none is due. Pure. */
export function incidentNotice(problem: Problem, roster: CrewRoster, departments: readonly Department[], t: (key: string, vars?: Record<string, string>) => string): CrewNotice | null {
  if (!NOTIFIED_KINDS.has(problem.kind) || problem.muted) return null;
  const botId = problem.botId;
  const department = botId ? departments.find((entry) => entry.botIds.includes(botId)) : undefined;
  if (department?.chiefId && department.chiefId !== botId && roster.bots.some((bot) => bot.id === department.chiefId)) return null;
  const record = problem.chat.kind === "bot" ? roster.bots.find((bot) => bot.id === problem.chat.id) : roster.channels.find((channel) => channel.id === problem.chat.id);
  const who = (botId ? roster.bots.find((bot) => bot.id === botId)?.name : undefined) ?? record?.name ?? t("shell.someone");
  return { kind: "failed", chat: problem.chat, title: t("notices.incident.title", { who }), body: problem.error || t("notices.incident.body") };
}

/** Sends a problem's notice through Crew's one notification path (its rules, banner and feed). */
export function incidentNotifier(ctx: CrewFeatureContext): (problem: Problem) => Promise<void> {
  return async (problem) => {
    if (!NOTIFIED_KINDS.has(problem.kind) || problem.muted || !runningShell()) return;
    const departments = await readDepartmentsFile(dirname(ctx.dataDir)).catch(() => []);
    const t = (key: string, vars?: Record<string, string>) => translate(runningShell()?.locale ?? "en", key, vars);
    const notice = incidentNotice(problem, ctx.roster(), departments, t);
    if (notice) notifyCrew(notice);
  };
}
