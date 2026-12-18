import { expect, it } from "vitest";
import type { ToolView } from "../../events.js";
import { stepIdsIn } from "./state.js";
import { browserStepLabel } from "./StepStrip.js";

const tool = (name: string, args: Record<string, unknown>) => ({ name, args, done: true, error: false, output: "" }) as unknown as ToolView;

it("labels browser steps in plain words and finds their pictures", () => {
  expect(browserStepLabel(tool("browser_click", { target: "Search button" }))).toBe("Clicked Search button");
  expect(browserStepLabel(tool("browser_open", { url: "https://example.com/a" }))).toBe("Opened example.com");
  expect(browserStepLabel(tool("browser_navigate", { action: "back" }))).toBe("Went back");
  expect(browserStepLabel(tool("browser_check", { checked: false, target: "Newsletter" }))).toBe("Unchecked Newsletter");
  expect(browserStepLabel(tool("browser_request_sign_in", { reason: "Sign in to the bank" }))).toBe("Asked you: Sign in to the bank");
  expect(browserStepLabel(tool("browser_dialog", { accept: true }))).toBe("Accepted a dialog");
  expect(stepIdsIn("Clicked.\nStep f-mabc123-0123abcd.")).toEqual(["f-mabc123-0123abcd"]);
});
