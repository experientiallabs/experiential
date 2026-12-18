import { expect, it } from "vitest";
import { shortcutLabel } from "./ComputerSettings.js";
import { stepLabel } from "./FrameStrip.js";
import { frameIdsIn } from "./state.js";

const tool = (name: string, args: Record<string, unknown>) => ({ name, args, output: "", done: true, error: false });

it("labels computer steps in plain words", () => {
  expect(stepLabel(tool("computer_click", { x: 1, y: 2, target: "Send button" }))).toBe("Clicked Send button");
  expect(stepLabel(tool("computer_key", { keys: "cmd+c" }))).toBe("Pressed cmd+c");
  expect(stepLabel(tool("computer_type", { text: "x".repeat(50), target: undefined }))).toBe(`Typed into "${"x".repeat(40)}..."`);
  expect(stepLabel(tool("computer_screenshot", {}))).toBe("Looked at the screen");
  expect(stepLabel(tool("sandbox_exec", { command: "ls" }))).toBe("Ran in the sandbox: ls");
});

it("finds frame ids in a tool's output and writes shortcuts as macOS symbols", () => {
  expect(frameIdsIn("Clicked. Screenshot f-mbx12ab-0a1b2c3d (480×300) shows the screen now.")).toEqual(["f-mbx12ab-0a1b2c3d"]);
  expect(frameIdsIn(undefined)).toEqual([]);
  expect(shortcutLabel("CommandOrControl+Shift+Escape")).toBe("⌘⇧Esc");
});
