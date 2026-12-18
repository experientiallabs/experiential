import { describe, expect, it } from "vitest";
import { checkedToolPolicy, intersectEntries, mergeToolPolicies, permitsTool } from "./tool-policy.js";

describe("tool policy", () => {
  it("judges names and prefixes, with deny winning over allow", () => {
    const policy = { allow: ["read", "github_*"], deny: ["github_create_issue"] };
    expect(permitsTool(policy, { name: "read" })).toBe(true);
    expect(permitsTool(policy, { name: "github_get_commit" })).toBe(true);
    expect(permitsTool(policy, { name: "github_create_issue" })).toBe(false);
    expect(permitsTool(policy, { name: "bash" })).toBe(false);
    expect(permitsTool(undefined, { name: "bash" })).toBe(true);
    expect(permitsTool({ allow: [] }, { name: "read" })).toBe(false);
  });

  it("applies every scope whose prefix matches", () => {
    const policy = { scopes: [{ prefix: "slack_", readOnly: true }, { prefix: "slack_", allow: ["slack_read_channel", "slack_send_message"] }] };
    expect(permitsTool(policy, { name: "slack_read_channel", readOnly: true })).toBe(true);
    expect(permitsTool(policy, { name: "slack_send_message", readOnly: false })).toBe(false);
    expect(permitsTool(policy, { name: "slack_search_public", readOnly: true })).toBe(false);
    expect(permitsTool(policy, { name: "read" })).toBe(true);
  });

  it("intersects allow lists, keeping the narrower of two prefixes", () => {
    expect(intersectEntries(["github_*", "read"], ["github_get_*", "read", "bash"]).sort()).toEqual(["github_get_*", "read"]);
    expect(intersectEntries(["read"], [])).toEqual([]);
    expect(intersectEntries(["a*"], ["b*"])).toEqual([]);
  });

  it("merges policies: allow intersects, deny unions, the lowest limit wins", () => {
    expect(mergeToolPolicies([undefined, null])).toBeUndefined();
    const merged = mergeToolPolicies([
      { allow: ["read", "bash"], deny: ["web_search"], maxToolCalls: 50 },
      { deny: ["web_fetch"], maxToolCalls: 20, scopes: [{ prefix: "github_", readOnly: true }] },
      { allow: ["read"] },
    ]);
    expect(merged).toEqual({ allow: ["read"], deny: ["web_search", "web_fetch"], maxToolCalls: 20, scopes: [{ prefix: "github_", readOnly: true }] });
    // A fence that allows nothing stays a fence whatever else is merged.
    expect(mergeToolPolicies([{ allow: [] }, { allow: ["read"] }])?.allow).toEqual([]);
  });

  it("checks the shape at the boundary", () => {
    expect(checkedToolPolicy({ allow: ["read", "read"], maxToolCalls: 5 })).toEqual({ allow: ["read"], maxToolCalls: 5 });
    expect(() => checkedToolPolicy({ allow: ["mcp:*"] })).toThrow(/tool names or prefixes/);
    expect(() => checkedToolPolicy({ allow: ["a*b"] })).toThrow();
    expect(() => checkedToolPolicy({ maxToolCalls: 0 })).toThrow(/whole number/);
    expect(() => checkedToolPolicy({ scopes: [{ prefix: "" }] })).toThrow(/prefix/);
    expect(() => checkedToolPolicy([])).toThrow(/object/);
  });
});
