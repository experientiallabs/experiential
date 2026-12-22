import { expect, it } from "vitest";
import type { RunEvent } from "../../../../shared.js";
import { skillsChanged } from "./index.js";

const ev = (body: Record<string, unknown>): RunEvent => ({ seq: 0, ts: 0, ...body }) as RunEvent;

it("counts each skill file a review wrote once, and nothing it failed to write or that is not a skill", () => {
  expect(skillsChanged({ events: [
    ev({ type: "tool_start", id: "1", name: "write", args: { path: "skills/notes/SKILL.md" } }),
    ev({ type: "tool_start", id: "2", name: "edit", args: { path: "skills/notes/SKILL.md" } }),
    ev({ type: "tool_start", id: "3", name: "write", args: { path: "skills/plan/SKILL.md" } }),
    ev({ type: "tool_end", id: "3", name: "write", isError: true, output: "no", durationMs: 1 }),
    ev({ type: "tool_start", id: "4", name: "write", args: { path: "notes.md" } }),
  ] })).toBe(1);
});
