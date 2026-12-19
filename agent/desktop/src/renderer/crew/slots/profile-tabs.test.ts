import { afterEach, expect, it } from "vitest";
import { profilePages, profileRoute, profileTabs, setLivePanelTabs } from "./profile-tabs.js";

afterEach(() => { for (const id of ["test-live", "test-config", "test-work"]) profileTabs.unregister(id); setLivePanelTabs([]); });
const render = () => null;

it("routes a page to where it lives, and a live settings page to the panel", () => {
  profileTabs.register({ id: "test-live", label: "Live", appliesTo: ["bot"], place: "settings", usePanel: () => true, render });
  profileTabs.register({ id: "test-config", label: "Config", appliesTo: ["bot", "channel"], place: "settings", render });
  profileTabs.register({ id: "test-work", label: "Work", appliesTo: ["channel"], place: "work", render });
  expect(profileRoute("threads", "bot")).toBe("panel");
  expect(profileRoute("about", "bot")).toBe("settings");
  expect(profileRoute("test-config", "channel")).toBe("settings");
  expect(profileRoute("test-work", "channel")).toBe("work");
  // A page that does not apply to this kind of chat goes nowhere.
  expect(profileRoute("test-work", "bot")).toBeNull();
  expect(profileRoute("test-live", "bot")).toBe("settings");
  setLivePanelTabs(["test-live"]);
  expect(profileRoute("test-live", "bot")).toBe("panel");
  expect(profilePages("channel", "work").map((entry) => entry.id)).toContain("test-work");
  expect(profilePages("bot", "work").map((entry) => entry.id)).not.toContain("test-work");
});
