/** Holds the computer awake while bots work, as the settings allow. */
export class KeepAwake {
  private holding = false;
  constructor(private readonly hold: (on: boolean) => void) {}
  /** Recomputes the hold: only while a run is working, the setting is on, and on battery only when allowed. */
  update(state: { working: number; enabled: boolean; onBattery: boolean; allowOnBattery: boolean }): boolean {
    const want = state.enabled && state.working > 0 && (!state.onBattery || state.allowOnBattery);
    if (want !== this.holding) { this.holding = want; this.hold(want); }
    return want;
  }
  get active(): boolean { return this.holding; }
}
