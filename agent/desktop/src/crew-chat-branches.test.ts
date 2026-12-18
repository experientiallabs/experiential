import { describe, expect, it } from "vitest";
import { activePath, emptyMeta, linksOf, messageKey, newestLeaf, siblings } from "./crew-chat-branches.js";
import type { ConversationMeta, RunLink } from "./crew-chat-types.js";

const meta = (links: Record<string, RunLink> = {}, active: string | null = null): ConversationMeta => ({ ...emptyMeta(), links, active });

describe("linksOf", () => {
  it("makes legacy runs follow each other in order", () => {
    const links = linksOf(["a", "b", "c"], emptyMeta());
    expect([...links]).toEqual([["a", { parent: null }], ["b", { parent: "a" }], ["c", { parent: "b" }]]);
  });

  it("keeps a recorded link over the order", () => {
    const links = linksOf(["a", "b", "c"], meta({ c: { parent: "a", kind: "edit" } }));
    expect(links.get("b")).toEqual({ parent: "a" });
    expect(links.get("c")).toEqual({ parent: "a", kind: "edit" });
  });
});

describe("branches", () => {
  // a -> b -> c is the original thread (legacy, no links). d edits b's message; e regenerates c's reply.
  const runs = ["a", "b", "c", "d", "e"];
  const links: Record<string, RunLink> = { d: { parent: "a", kind: "edit" }, e: { parent: "b", kind: "regenerate" } };

  it("follows the newest child at each step", () => {
    expect(newestLeaf(runs, meta(links), "a")).toBe("d");
    expect(newestLeaf(runs, meta(links), "b")).toBe("e");
    expect(newestLeaf(runs, meta(links), "c")).toBe("c");
    expect(newestLeaf(runs.slice(0, 4), meta(links), "a")).toBe("d");
  });

  it("shows a plain thread from first to last", () => {
    expect(activePath(["a", "b", "c"], emptyMeta())).toEqual(["a", "b", "c"]);
    expect(activePath([], emptyMeta())).toEqual([]);
  });

  it("shows the edited branch after an edit", () => {
    const afterEdit = runs.slice(0, 4);
    expect(activePath(afterEdit, meta(links, "d"))).toEqual(["a", "d"]);
  });

  it("shows the regenerated reply after a regeneration", () => {
    expect(activePath(runs, meta(links, "e"))).toEqual(["a", "b", "e"]);
  });

  it("shows an older version after a switch to it", () => {
    expect(activePath(runs, meta(links, "c"))).toEqual(["a", "b", "c"]);
    expect(activePath(runs, meta(links, "d"))).toEqual(["a", "d"]);
  });

  it("falls back to the most recently started child at each step when the active run is unknown", () => {
    expect(activePath(runs, meta(links, "gone"))).toEqual(["a", "d"]);
    expect(activePath(runs, meta(links, null))).toEqual(["a", "d"]);
  });

  it("stops on a cycle of links", () => {
    const looped = meta({ a: { parent: "b" }, b: { parent: "a" } }, "a");
    expect(activePath(["a", "b"], looped).sort()).toEqual(["a", "b"]);
  });

  it("lists a message's versions oldest first", () => {
    expect(siblings(runs, meta(links), "b")).toEqual(["b", "d"]);
    expect(siblings(runs, meta(links), "d")).toEqual(["b", "d"]);
    expect(siblings(runs, meta(links), "c")).toEqual(["c", "e"]);
    expect(siblings(runs, meta(links), "a")).toEqual(["a"]);
  });
});

it("names one side of a run", () => {
  expect(messageKey("r1", "user")).toBe("r1:user");
  expect(messageKey("r1", "bot")).toBe("r1:bot");
});
