import { expect, it } from "vitest";
import { searchSettings } from "./SettingsDialog.js";

const sections = [
  { id: "general", label: "General", rows: ["Appearance", "Browser access"], advanced: false },
  { id: "crew-notifications", label: "Notifications", rows: ["Play a sound", "A bot finishes"], advanced: false },
  { id: "crew-diagnostics", label: "Diagnostics", rows: ["Diagnostics for a bug report", "Log"], advanced: true },
];

it("ranks exact and prefix matches first and finds rows inside sections", () => {
  expect(searchSettings("notif", sections)[0]).toMatchObject({ id: "crew-notifications" });
  expect(searchSettings("sound", sections)).toEqual([{ id: "crew-notifications", row: "Play a sound", score: 2.5, advanced: false }]);
  expect(searchSettings("log", sections)[0]).toMatchObject({ id: "crew-diagnostics", row: "Log", advanced: true });
  expect(searchSettings("  ", sections)).toEqual([]);
  expect(searchSettings("zebra", sections)).toEqual([]);
});
