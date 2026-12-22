import { describe, expect, it } from "vitest";
import { hasProfileField, profileSettings } from "./profile-proposal.js";

describe("profile proposal settings", () => {
  it("reads notifications and spoken replies, and refuses other values before anything is saved", () => {
    expect(profileSettings({ notifications: "needs-you", speak_replies: true })).toEqual({ notify: "needs-you", readAloud: true });
    expect(profileSettings({})).toEqual({});
    expect(() => profileSettings({ notifications: "sometimes" })).toThrow("all, needs-you or off");
    expect(() => profileSettings({ speak_replies: "yes" })).toThrow("true or false");
    expect(hasProfileField({ speak_replies: false })).toBe(true);
  });
});
