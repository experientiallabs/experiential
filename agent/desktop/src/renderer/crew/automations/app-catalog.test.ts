import { expect, it } from "vitest";
import { appEventChoices } from "./app-catalog.js";

it("names a connector's message and calendar tools as events (GP-58)", () => {
  expect(appEventChoices([{ name: "fixture__echo" }, { name: "fixture__list_messages" }])).toEqual([{ kind: "new-message", tool: "fixture__list_messages" }]);
  expect(appEventChoices([{ name: "gmail_search_emails" }, { name: "calendar_list_events" }]).map((choice) => choice.kind)).toEqual(["new-message", "new-event"]);
  expect(appEventChoices([{ name: "send_message_draft" }, { name: "echo" }])).toEqual([]);
});
