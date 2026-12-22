/**
 * When the window's page process dies (a crash, the system killing it), the window reloads its page,
 * so the person is back in the app within seconds. A page that keeps dying is left alone after
 * `limit` deaths within `windowMs` and the person is told once, instead of a reload loop.
 */
export interface RecoveryHost {
  reload(): void;
  log(message: string): void;
  /** The page died too often to reload again. */
  giveUp(): void;
  now?(): number;
}

export function rendererRecovery(host: RecoveryHost, limit = 3, windowMs = 60_000): (reason: string) => void {
  const deaths: number[] = [];
  let stopped = false;
  return (reason) => {
    if (stopped) return;
    const now = host.now?.() ?? Date.now();
    while (deaths.length && now - deaths[0]! > windowMs) deaths.shift();
    deaths.push(now);
    host.log(`The window's page process ended (${reason}); ${deaths.length > limit ? "not reloading again" : "reloading"}.`);
    if (deaths.length > limit) { stopped = true; host.giveUp(); return; }
    host.reload();
  };
}
