/** How long the app took from its process starting to its window being ready to show (Diagnostics). */
let readyMs: number | null = null;
/** Called once, when the window is first ready to show. */
export function markWindowReady(now = performance.now()): void { if (readyMs === null) readyMs = Math.round(now); }
export function startedInMs(): number | null { return readyMs; }
