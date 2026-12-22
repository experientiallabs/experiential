/**
 * GP-58: "When I arrive". An arrival routine runs the first time the person comes back to the app
 * (the window gains focus) after at least its idle hours away, and at most once a local day. Away
 * starts when the window loses focus.
 */
import { wallClock } from "./schedule.js";
import type { AutomationEngine } from "./engine.js";
import type { AutomationStore } from "./store.js";

const HOUR = 3_600_000;
const dayOf = (at: number, timeZone: string) => { const wall = wallClock(at, timeZone); return `${wall.year}-${wall.month}-${wall.day}`; };

export class ArrivalWatcher {
  /** When the window last lost focus; null while it has focus. */
  private awaySince: number | null;
  constructor(private readonly store: AutomationStore, private readonly engine: AutomationEngine, private readonly now: () => number, startedAway: number | null = null) {
    this.awaySince = startedAway;
  }

  left(): void { this.awaySince ??= this.now(); }

  /** The window has focus again: each arrival routine whose idle hours passed runs once today. */
  async arrived(): Promise<number> {
    const now = this.now();
    const away = this.awaySince;
    this.awaySince = null;
    if (away === null) return 0;
    let fired = 0;
    for (const automation of this.store.automations) {
      if (automation.kind !== "arrival" || !automation.enabled || !automation.arrival) continue;
      if (now - away < automation.arrival.idleHours * HOUR) continue;
      const today = dayOf(now, automation.timeZone);
      if (automation.arrival.lastDay === today) continue;
      automation.arrival.lastDay = today;
      await this.store.saveAutomations();
      await this.engine.fire(automation, "arrival", now);
      fired += 1;
    }
    return fired;
  }
}
