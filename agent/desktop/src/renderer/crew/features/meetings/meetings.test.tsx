import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import { AUDIO_EXTENSIONS as HOST_EXTENSIONS, AUDIO_MAX_BYTES as HOST_MAX } from "../../../../main/crew-features/meetings.js";
import { MeetingNotesCard, VoiceNoteCard } from "./MeetingCards.js";
import { parseLine } from "./MeetingsPage.js";
import { MAX_RECORDING_MS, nextStep, PAUSE_MS, PIECE_MAX_MS, PIECE_MIN_MS, SILENCE_STOP_MS } from "./recorder.js";
import { AUDIO_EXTENSIONS, AUDIO_MAX_BYTES, clock, shortDate } from "./state.js";
import type { CrewView } from "../../slots/types.js";

it("accepts the same audio files as the host", () => {
  expect(AUDIO_EXTENSIONS).toEqual(HOST_EXTENSIONS);
  expect(AUDIO_MAX_BYTES).toBe(HOST_MAX);
});

it("cuts pieces at pauses, and stops on long silence or the length limit", () => {
  expect(nextStep({ pieceMs: PIECE_MIN_MS - 1, quietMs: PAUSE_MS, totalMs: 1 })).toBe("continue");
  expect(nextStep({ pieceMs: PIECE_MIN_MS, quietMs: PAUSE_MS - 1, totalMs: 1 })).toBe("continue");
  expect(nextStep({ pieceMs: PIECE_MIN_MS, quietMs: PAUSE_MS, totalMs: 1 })).toBe("cut");
  expect(nextStep({ pieceMs: PIECE_MAX_MS, quietMs: 0, totalMs: 1 })).toBe("cut");
  expect(nextStep({ pieceMs: 1, quietMs: SILENCE_STOP_MS, totalMs: 1 })).toBe("silence");
  expect(nextStep({ pieceMs: 1, quietMs: 0, totalMs: MAX_RECORDING_MS })).toBe("max-length");
});

it("reads transcript lines, trusting only the note's speakers", () => {
  expect(parseLine("[1:05] Speaker 2: Ship it.", ["Speaker 1", "Speaker 2"])).toEqual({ at: "1:05", speaker: "Speaker 2", text: "Ship it." });
  expect(parseLine("[1:02:05] Note: no speakers here.", [])).toEqual({ at: "1:02:05", text: "Note: no speakers here." });
  expect(parseLine("plain", [])).toEqual({ at: "", text: "plain" });
  expect(clock(3_725_000)).toBe("1:02:05");
  expect(shortDate(`${new Date().getFullYear()}-01-05`)).toBe("Jan 5");
});

it("renders the notes card from what the bot wrote", () => {
  const html = renderToStaticMarkup(<MeetingNotesCard tool={{ name: "post_meeting_notes", done: true, error: false, output: "Saved", args: {
    note_id: "n1", title: "Budget review", summary: "The budget passed.", decisions: ["Approve Q1"],
    action_items: [{ item: "Send numbers", owner: "Ana", due: "Friday" }], open_questions: ["Hiring?"], attendees: ["Ana", "Ben"],
  } }} />);
  expect(html).toContain("Budget review");
  expect(html).toContain("Ana, Ben");
  expect(html).toContain("The budget passed.");
  expect(html).toContain("<strong>Ana</strong>Send numbers");
  expect(html).toContain("Open questions");
  expect(html).toContain("Open note");
});

it("renders a voice note with Play once it is made", () => {
  const view = { conversationId: "c" } as unknown as CrewView;
  const html = renderToStaticMarkup(<VoiceNoteCard view={view} tool={{ name: "send_voice_note", done: true, error: false, output: "Voice note voice-notes/a.mp3 (3.4 s).", args: { text: "Hello team." } }} />);
  expect(html).toContain("Hello team.");
  expect(html).toContain("0:03");
  expect(html).toContain("Play");
});
