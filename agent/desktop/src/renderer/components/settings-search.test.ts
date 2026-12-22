import { expect, it } from "vitest";
import { searchSettings } from "./SettingsDialog.js";

const sections = [
  { id: "general", label: "General", rows: ["Appearance", "Browser access", "Keep commands in the chat's folder"], advanced: false },
  { id: "connectors", label: "Connectors", rows: ["GitHub", "Slack", "Add a connector"], advanced: false },
  { id: "about", label: "About", rows: ["Version", "Open-source notices"], advanced: true },
];

it("ranks exact and prefix matches first and finds rows inside sections", () => {
  expect(searchSettings("conn", sections)[0]).toMatchObject({ id: "connectors" });
  expect(searchSettings("slack", sections)).toEqual([{ id: "connectors", row: "Slack", score: 0.5, advanced: false }]);
  expect(searchSettings("notices", sections)[0]).toMatchObject({ id: "about", row: "Open-source notices", advanced: true });
  expect(searchSettings("  ", sections)).toEqual([]);
  expect(searchSettings("zebra", sections)).toEqual([]);
});
