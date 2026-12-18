import { expect, it } from "vitest";
import type { CrewRunPlan } from "../../crew-features/types.js";
import type { CrewBot } from "../../../shared.js";
import { browserTools, pictureViewer } from "./tools.js";
import type { BrowserToolsDeps } from "./tool-kit.js";

// The tools run against a real browser in crew-features/bot-browser.test.ts; this pins their surface.
it("offers the browser tools with schemas, asking first except for the sign-in request and pictures", () => {
  const speaker = { id: "b1", name: "Nova", conversationId: "c1" } as CrewBot;
  const plan: CrewRunPlan = { chat: { kind: "bot", id: "b1" }, conversationId: "c1", prompt: "", speaker, teammates: [] };
  const tools = browserTools(plan, { folder: "/files/b1" } as BrowserToolsDeps);
  expect(tools.map((tool) => tool.name)).toEqual(["browser_status", "browser_open", "browser_navigate", "browser_snapshot", "browser_read", "browser_screenshot", "browser_click",
    "browser_fill", "browser_type", "browser_press", "browser_select", "browser_check", "browser_hover", "browser_drag", "browser_scroll", "browser_upload", "browser_wait",
    "browser_dialog", "browser_tabs", "browser_close", "browser_restart", "browser_eval", "browser_request_sign_in"]);
  expect(tools.filter((tool) => tool.approval === "never").map((tool) => tool.name)).toEqual(["browser_request_sign_in"]);
  for (const tool of tools) expect(tool.parameters).toMatchObject({ type: "object", additionalProperties: false });
  expect(tools.find((tool) => tool.name === "browser_upload")!.description).toContain("/files/b1");
  expect(pictureViewer(plan, {} as never)).toMatchObject({ name: "browser_view_picture", approval: "never", readOnly: true });
});
