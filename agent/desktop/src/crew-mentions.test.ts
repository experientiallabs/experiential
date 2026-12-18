import { describe, expect, it } from "vitest";
import { mentionMatches, mentionQuery, parseMentions } from "./crew-mentions.js";

const targets = [
  { id: "a", name: "Nova", aliases: ["nova"] },
  { id: "b", name: "Nova Prime", aliases: ["nova-prime"] },
  { id: "c", name: "Orin" },
  { id: "d", name: "Research", botIds: ["c", "a"] },
];

describe("parseMentions", () => {
  it("matches the longest name first, at a boundary, in first-mention order", () => {
    expect(parseMentions("@Orin then @nova prime, then @Nova", targets).botIds).toEqual(["c", "b", "a"]);
    expect(parseMentions("@Novak and mail@Orin", targets)).toMatchObject({ botIds: [], unknown: ["novak"] });
  });
  it("tags a department's bots, @everyone, and ignores code and quotes", () => {
    expect(parseMentions("@Research go", targets).botIds).toEqual(["c", "a"]);
    expect(parseMentions("@everyone hi", targets).everyone).toBe(true);
    expect(parseMentions("see `@Orin` and \"@Nova\"\n> @Orin", targets).botIds).toEqual([]);
  });
  it("refuses a name two targets share", () => {
    expect(parseMentions("@Twin", [{ id: "x", name: "Twin" }, { id: "y", name: "twin" }]).ambiguous).toEqual([{ name: "Twin", ids: ["x", "y"] }]);
  });
});

describe("the @ menu", () => {
  it("finds the query at the caret and ranks names that start with it", () => {
    expect(mentionQuery("hi @No", 6)).toEqual({ start: 3, query: "No" });
    expect(mentionQuery("mail@No", 7)).toBeNull();
    expect(mentionMatches(targets, "or").map((target) => target.id)).toEqual(["c"]);
    expect(mentionMatches(targets, "e").map((target) => target.id)).toEqual(["b", "d"]);
  });
});
