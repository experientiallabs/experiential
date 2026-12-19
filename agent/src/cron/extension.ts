/**
 * Crons in the terminal UI: `/cron` (the `exp-code cron` commands, plus `open` and `tab`), and the
 * scheduler that runs due crons while this terminal UI is open, each in the crons tab.
 *
 * The scheduler checks every 30 seconds (first a few seconds after start) and runs due crons one
 * after another, under the same locks as `exp-code cron tick`, so a second open exp-code or the
 * background agent never runs the same cron twice. A run's session goes in the crons tab, where it
 * can be watched; it keeps running whichever tab is in front.
 */

import type { ExtensionFactory } from "@earendil-works/pi-coding-agent";
import type { GatewayConfig } from "../gateway/config.js";
import type { GatewayWireApi } from "../gateway/models.js";
import { tabController } from "../tabs/install.js";
import { describeLogEntry, executeCronCommand, splitWords } from "./command.js";
import { cronTick, type CronRunDeps, runLocked } from "./runner.js";
import { createCronSession } from "./session.js";
import type { CronStore } from "./store.js";

export interface CronUiOptions {
  store: CronStore;
  home: string;
  env: NodeJS.ProcessEnv;
  gateway: GatewayConfig | null;
  wire?: GatewayWireApi;
  /** Check interval (tests). */
  intervalMs?: number;
  /** First check after start (tests). */
  firstCheckMs?: number;
}

const SUBCOMMANDS = ["list", "add", "pause", "resume", "remove", "run", "logs", "open", "tab", "install", "uninstall", "help"].map((value) => ({ value, label: value, description: "" }));

/** The scheduler and `/cron` of one terminal UI process. */
export class CronUi {
  private timer: NodeJS.Timeout | undefined;
  private ticking = false;

  constructor(private readonly options: CronUiOptions) {}

  /** What running a cron here needs: its session is shown in the crons tab. */
  deps(): CronRunDeps {
    const { gateway, home, env, wire, store } = this.options;
    if (gateway === null) throw new Error("No gateway key: crons cannot run. Run exp-code login.");
    return {
      store,
      createSession: (job, sessionDir) => createCronSession(job, sessionDir, { home, env, gateway, ...(wire === undefined ? {} : { wire }) }),
      onSession: async (job, handle) => {
        await tabController()?.showCronSession(handle, `cron ${job.id}`);
      },
      keepSession: (handle) => tabController()?.holds(handle.session) === true
    };
  }

  /** Start checking for due crons (once per process). */
  start(): void {
    if (this.timer !== undefined || this.options.gateway === null) return;
    const check = () => void this.tick();
    this.timer = setTimeout(() => {
      check();
      this.timer = setInterval(check, this.options.intervalMs ?? 30_000);
      this.timer.unref();
    }, this.options.firstCheckMs ?? 5_000);
    this.timer.unref();
  }

  stop(): void {
    if (this.timer !== undefined) clearInterval(this.timer);
    this.timer = undefined;
  }

  /** Run what is due now; one tick at a time. */
  async tick(): Promise<void> {
    if (this.ticking) return;
    this.ticking = true;
    try {
      await cronTick(this.deps());
    } catch {
      // A failed check (no gateway, a broken cron file) is retried at the next one.
    } finally {
      this.ticking = false;
    }
  }

  /** The `/cron` extension. */
  extension(): ExtensionFactory {
    return (pi) => {
      pi.on("session_start", (_event, ctx) => {
        if (ctx.mode === "tui") this.start();
      });
      pi.registerCommand("cron", {
        description: "Scheduled prompts: /cron list, /cron add \"every weekday at 9\" \"prompt\", pause, resume, remove, run, logs, open <id>, tab",
        getArgumentCompletions: (prefix) => {
          const items = SUBCOMMANDS.filter((item) => item.value.startsWith(prefix.trim()));
          return items.length > 0 ? items : null;
        },
        handler: async (args, ctx): Promise<void> => {
          const notify = (text: string, type: "info" | "warning" | "error" = "info"): void => {
            if (ctx.hasUI) ctx.ui.notify(text, type);
            else process.stdout.write(`${text}\n`);
          };
          let words: string[];
          try {
            words = splitWords(args);
          } catch (error) {
            notify(`/cron: ${(error as Error).message}`, "error");
            return;
          }
          const store = this.options.store;
          const [sub, id] = words;
          if (sub === "open" || sub === "tab") {
            const controller = tabController();
            if (controller === undefined) return notify("Tabs work in the interactive terminal UI; open a transcript with exp-code --session <file> (exp-code cron logs shows them).", "warning");
            if (sub === "tab" && (await controller.showCronTab())) return undefined;
            const job = id === undefined ? undefined : store.get(id);
            if (sub === "open" && job === undefined) return notify(id === undefined ? "Usage: /cron open <id>" : `No cron ${id}.`, "warning");
            const runs = (job === undefined ? store.list() : [job]).flatMap((each) => store.logs(each.id)).filter((entry) => entry.kind === "run" && entry.sessionFile !== undefined);
            const latest = runs.sort((a, b) => a.at - b.at).at(-1);
            if (latest?.kind !== "run" || latest.sessionFile === undefined) return notify(job === undefined ? "No cron has run yet." : `Cron ${job.id} has not run yet.`, "info");
            const file = latest.sessionFile;
            setTimeout(() => void controller.openSession(file).catch((error: unknown) => notify(`/cron: ${(error as Error).message}`, "error")), 0);
            return;
          }
          if (sub === "run") {
            const job = id === undefined ? undefined : store.get(id);
            if (job === undefined) return notify(id === undefined ? "Usage: /cron run <id>" : `No cron ${id}.`, "warning");
            let deps: CronRunDeps;
            try {
              deps = this.deps();
            } catch (error) {
              return notify((error as Error).message, "error");
            }
            notify(`Running cron ${job.id} in the crons tab (Alt+. / Alt+, to switch there).`);
            // In the background: this tab stays usable while the run goes on.
            void runLocked(job, Date.now(), "manual", deps).then((outcome) => {
              if (outcome.kind === "busy") notify(`Cron ${job.id} is already running (process ${outcome.pid}).`, "warning");
              if (outcome.kind === "ran") notify(`Cron ${job.id}: ${describeLogEntry({ kind: "run", at: Date.now(), ...outcome.record }, job.timeZone)}`, outcome.record.status === "done" ? "info" : "warning");
            });
            return;
          }
          const lines: string[] = [];
          await executeCronCommand(words, {
            store,
            cwd: ctx.cwd,
            out: (line) => lines.push(line),
            install: { env: this.options.env, home: this.options.home },
            refuse: { tick: "The terminal UI runs due crons by itself; exp-code cron tick is for the background agent." }
          });
          if (lines.length > 0) notify(lines.join("\n"), lines.some((line) => line.startsWith("exp-code cron:")) ? "error" : "info");
        }
      });
    };
  }
}
