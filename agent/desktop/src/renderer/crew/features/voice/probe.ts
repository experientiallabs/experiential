/**
 * Voice latency marks, for measuring a call's turn without changing it: the end of your turn, the
 * transcript, the message sent, the reply's first words, the reply finished and its first sound.
 * Inert: nothing reads it in the app. A test or a developer reads `window.__crewVoiceProbe`.
 */
export type ProbeMark = "turn-ended" | "transcribed" | "sent" | "reply-started" | "reply-ended" | "first-audio" | "dictation-stopped" | "dictation-text";

export interface VoiceProbe {
  marks: { mark: ProbeMark; at: number; detail?: string }[];
  /** Milliseconds from one mark to the next mark of another kind, for the latest turn. */
  between(from: ProbeMark, to: ProbeMark): number | null;
  clear(): void;
}

const LIMIT = 400;
const probe: VoiceProbe = {
  marks: [],
  between(from, to) {
    const start = this.marks.findLast((entry) => entry.mark === from);
    const end = start && this.marks.find((entry) => entry.mark === to && entry.at >= start.at);
    return start && end ? Math.round(end.at - start.at) : null;
  },
  clear() { this.marks = []; },
};
if (typeof window !== "undefined") Object.defineProperty(window, "__crewVoiceProbe", { value: probe, configurable: true });

export function mark(name: ProbeMark, detail?: string): void {
  probe.marks.push({ mark: name, at: performance.now(), ...(detail ? { detail } : {}) });
  if (probe.marks.length > LIMIT) probe.marks.splice(0, probe.marks.length - LIMIT);
}
