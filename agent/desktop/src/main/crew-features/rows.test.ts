import { describe, expect, it } from "vitest";
import type { RunEvent, Turn } from "../../shared.js";
import { lastLine } from "./rows.js";

const turn = (index: number, events: Partial<RunEvent>[]): Turn => ({ id: `r${index}`, index, events: events.map((event, seq) => ({ seq, ts: 100 + index, ...event })) as RunEvent[] });

describe("a row's last line", () => {
  it("is the newest reply, cut to one line", () => {
    const turns = [turn(1, [{ type: "run_start", prompt: "Hi" } as Partial<RunEvent>, { type: "text", delta: "Hello\n\nthere" } as Partial<RunEvent>])];
    expect(lastLine(turns)).toEqual({ from: "bot", text: "Hello there", at: 101 });
  });
  it("is the person's message when nothing came back yet, and nothing for an empty history", () => {
    const turns = [turn(1, [{ type: "run_start", prompt: "Old" } as Partial<RunEvent>, { type: "text", delta: "Old reply" } as Partial<RunEvent>]), turn(2, [{ type: "run_start", prompt: "Draft  the plan" } as Partial<RunEvent>])];
    expect(lastLine(turns)).toEqual({ from: "you", text: "Draft the plan", at: 102 });
    expect(lastLine([])).toBeNull();
  });
});
