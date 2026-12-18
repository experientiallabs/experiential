/**
 * Which reply of each conversation the person has not seen yet: the first run that ended while the
 * conversation was not open. Opening the conversation shows the mark; leaving it clears the mark.
 */
export class UnseenRuns {
  private marks: Record<string, string>;
  private visible: string | null = null;

  constructor(saved: unknown = {}) {
    this.marks = {};
    if (saved && typeof saved === "object" && !Array.isArray(saved)) {
      for (const [conversation, run] of Object.entries(saved as Record<string, unknown>)) if (typeof run === "string" && run) this.marks[conversation] = run;
    }
  }

  /** The open conversation, as the window last reported it. */
  get open(): string | null { return this.visible; }

  /** A run ended. Returns true when it became the conversation's first unseen reply. */
  ended(conversationId: string, runId: string): boolean {
    if (conversationId === this.visible || this.marks[conversationId]) return false;
    this.marks[conversationId] = runId;
    return true;
  }

  /**
   * The window shows `conversationId` (null: none). Leaving a conversation clears its mark, so the
   * divider stays only while the person is still in the chat they opened.
   * Returns the first unseen run of the conversation now open, and whether the marks changed.
   */
  show(conversationId: string | null): { first: string | null; changed: boolean } {
    let changed = false;
    if (this.visible && this.visible !== conversationId && this.marks[this.visible]) {
      delete this.marks[this.visible];
      changed = true;
    }
    this.visible = conversationId;
    return { first: conversationId ? this.marks[conversationId] ?? null : null, changed };
  }

  /** The conversation is gone. Returns true when it had a mark. */
  forget(conversationId: string): boolean {
    if (this.visible === conversationId) this.visible = null;
    if (!this.marks[conversationId]) return false;
    delete this.marks[conversationId];
    return true;
  }

  snapshot(): Record<string, string> { return { ...this.marks }; }
}

/** What the window needs to decide on the guided tour and the first-chat hints. */
export interface TourState {
  /** The person finished or skipped the tour. */
  done: boolean;
  /** The tour and the hints never show (EXP_CODE_DESKTOP_ONBOARDING=off, for tests and managed installs). */
  disabled: boolean;
  /** Bots whose first-conversation hint was shown. */
  hinted: string[];
}

export function tourStateOf(saved: unknown, disabled: boolean): TourState {
  const value = (saved && typeof saved === "object" ? saved : {}) as { done?: unknown; hinted?: unknown };
  const hinted = Array.isArray(value.hinted) ? value.hinted.filter((id): id is string => typeof id === "string").slice(-500) : [];
  return { done: value.done === true, disabled, hinted };
}

/** The tour stays off when onboarding is switched off, unless EXP_CODE_DESKTOP_TOUR=on asks for it. */
export function tourDisabled(env: Record<string, string | undefined>): boolean {
  if (env.EXP_CODE_DESKTOP_TOUR === "on") return false;
  if (env.EXP_CODE_DESKTOP_TOUR === "off") return true;
  return env.EXP_CODE_DESKTOP_ONBOARDING === "off";
}
