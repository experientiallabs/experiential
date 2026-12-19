/** One stop of the guided tour: what to light up, and the line shown beside it. */
export interface TourStep {
  id: "bots" | "new-bot" | "message" | "model" | "tabs" | "settings";
  /** Locale key of the step's one line. */
  text: string;
  /** Finds the element to light up; null when it is not on screen (a hidden panel), and the step is skipped. */
  find(root: ParentNode): Element | null;
}

const last = (root: ParentNode, selector: string) => { const all = root.querySelectorAll(selector); return all.length ? all[all.length - 1]! : null; };
const composer = (root: ParentNode) => root.querySelector("main textarea")?.parentElement ?? null;

export const tourSteps: readonly TourStep[] = [
  { id: "bots", text: "tour.bots", find: (root) => root.querySelector("nav[aria-label='Crew'] .crew-section") },
  { id: "new-bot", text: "tour.newBot", find: (root) => root.querySelector("nav[aria-label='Crew'] .crew-section .sidebar-group-heading button") },
  { id: "message", text: "tour.message", find: composer },
  // The model name is the last short label among the controls under the message box.
  { id: "model", text: "tour.model", find: (root) => { const box = composer(root); return box ? last(box, ":scope > div .truncate.px-1") : null; } },
  { id: "tabs", text: "tour.tabs", find: (root) => root.querySelector(".crew-bp-tabs [role='tablist'], .crew-profile-tabs [role='tablist']") },
  { id: "settings", text: "tour.settings", find: (root) => root.querySelector(".account-footer") },
];

/** Where the tour is: the steps that have something on screen, and the one shown. */
export interface TourPosition { steps: readonly TourStep[]; index: number }

/** The steps whose target is on screen right now. */
export function visibleSteps(root: ParentNode, steps: readonly TourStep[] = tourSteps): TourStep[] {
  return steps.filter((step) => visible(step.find(root)));
}
function visible(element: Element | null): boolean {
  if (!element) return false;
  const box = element.getBoundingClientRect();
  return box.width > 0 && box.height > 0;
}

export type TourMove = "next" | "back";
/** The next position, or null when the tour is over. */
export function moveTour(position: TourPosition, move: TourMove): TourPosition | null {
  switch (move) {
    case "next": return position.index + 1 < position.steps.length ? { ...position, index: position.index + 1 } : null;
    case "back": return { ...position, index: Math.max(0, position.index - 1) };
  }
}

/** Whether to start the tour on its own: once, after onboarding, with a bot and a chat on screen. */
export function shouldStartTour(input: { done: boolean; disabled: boolean; onboardingNeeded: boolean; bots: number; chatOpen: boolean; dialogOpen: boolean }): boolean {
  return !input.done && !input.disabled && !input.onboardingNeeded && input.bots > 0 && input.chatOpen && !input.dialogOpen;
}

/** Where the callout goes: below the target when it fits, else above, else beside; always inside the window. */
export function calloutPlace(target: { top: number; left: number; width: number; height: number }, callout: { width: number; height: number },
  window: { width: number; height: number }, gap = 12): { top: number; left: number } {
  const margin = 16;
  const clampLeft = (left: number) => Math.min(Math.max(margin, left), Math.max(margin, window.width - callout.width - margin));
  const clampTop = (top: number) => Math.min(Math.max(margin, top), Math.max(margin, window.height - callout.height - margin));
  const below = target.top + target.height + gap;
  if (below + callout.height + margin <= window.height) return { top: below, left: clampLeft(target.left) };
  const above = target.top - gap - callout.height;
  if (above >= margin) return { top: above, left: clampLeft(target.left) };
  const right = target.left + target.width + gap;
  if (right + callout.width + margin <= window.width) return { top: clampTop(target.top), left: right };
  return { top: clampTop(target.top), left: clampLeft(target.left - gap - callout.width) };
}
