import { describe, expect, it } from "vitest";
import type { CrewBot, CrewChannel, CrewFolder, CrewPlace, CrewPlaces, CrewRoster } from "../../../shared.js";
import { botsInPlace, chatsInPlace, folderOf, groupByPlace, groupsShown, matchingPlaces, nameClash, placeIdOf, placeInitials, placeLabel, placeOfWorkspace, shownPlaces, sidebarPlace } from "./model.js";

const priv: CrewPlace = { id: "private", kind: "private", path: null, name: "Private", color: null };
const app: CrewPlace = { id: "a", kind: "project", path: "/work/app", name: "App", color: "blue" };
const site: CrewPlace = { id: "s", kind: "project", path: "/work/site", name: "Main site", color: null };
const places: CrewPlaces = { places: [priv, app, site], together: false };
const bot = (id: string, folder: CrewFolder) => ({ id, settings: { folder } }) as unknown as CrewBot;
const bots = [bot("1", { kind: "private" }), bot("2", { kind: "project", path: "/work/app/" }), bot("3", { kind: "project", path: "/work/site" }), bot("4", { kind: "project", path: "/elsewhere" })];

describe("places model", () => {
  it("finds a folder's place, ignoring a trailing separator", () => {
    expect(placeIdOf({ kind: "private" }, places)).toBe("private");
    expect(placeIdOf({ kind: "project", path: "/work/app/" }, places)).toBe("a");
    expect(placeIdOf({ kind: "project", path: "/nope" }, places)).toBeNull();
  });

  it("filters bots and channels by place", () => {
    expect(botsInPlace(bots, places, "a").map((entry) => entry.id)).toEqual(["2"]);
    expect(botsInPlace(bots, places, "all")).toHaveLength(4);
    const roster: CrewRoster = { bots, channels: [{ id: "c", folder: { kind: "project", path: "/work/site" } } as unknown as CrewChannel] };
    expect(chatsInPlace(roster, places, "s")).toEqual({ bots: [bots[2]], channels: roster.channels });
    expect(chatsInPlace(roster, places, "private").channels).toEqual([]);
  });

  it("groups bots per place in rail order; unlisted folders go with the private place", () => {
    expect(groupByPlace(bots, places).map((group) => [group.place.id, group.bots.map((entry) => entry.id)])).toEqual([["private", ["1", "4"]], ["a", ["2"]], ["s", ["3"]]]);
  });

  it("lists every place together only when asked and there are two", () => {
    expect(sidebarPlace(places, "a")).toBe("a");
    expect(sidebarPlace({ ...places, together: true }, "a")).toBe("all");
    expect(groupsShown({ ...places, together: true })).toBe(true);
    expect(groupsShown({ places: [priv], together: true })).toBe(false);
  });

  it("reads a conversation's place from its workspace", () => {
    expect(placeOfWorkspace("/work/app", places).id).toBe("a");
    expect(placeOfWorkspace("/app-data/bots/1", places).id).toBe("private");
    expect(folderOf(app)).toEqual({ kind: "project", path: "/work/app" });
    expect(folderOf(priv)).toEqual({ kind: "private" });
  });

  it("makes initials", () => {
    expect(placeInitials("Main site")).toBe("MS");
    expect(placeInitials("app")).toBe("A");
    expect(placeInitials("my-repo")).toBe("MR");
    expect(placeInitials("  ")).toBe("?");
  });

  it("shows the first seven and the open place past eight", () => {
    const many = Array.from({ length: 11 }, (_, index) => ({ ...app, id: `p${index}`, name: `P${index}` }));
    expect(shownPlaces(many.slice(0, 8), "all")).toEqual({ shown: many.slice(0, 8), more: false });
    expect(shownPlaces(many, "p10").shown.map((place) => place.id)).toEqual(["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p10"]);
    expect(shownPlaces(many, "p2").shown.at(-1)?.id).toBe("p7");
  });

  it("matches every typed word", () => {
    expect(matchingPlaces(places.places, "main SI").map((place) => place.id)).toEqual(["s"]);
    expect(matchingPlaces(places.places, "work").map((place) => place.id)).toEqual(["a", "s"]);
    expect(matchingPlaces(places.places, "zzz")).toEqual([]);
  });

  it("labels tiles and checks name clashes", () => {
    expect(placeLabel(app, 2, false)).toBe("App: 2 bots working");
    expect(placeLabel(app, 0, true)).toBe("App: needs you");
    expect(placeLabel({ ...app, missing: true } as CrewPlace, 1, false)).toBe("App: Folder not found");
    expect(placeLabel(app, 0, false)).toBe("App");
    expect(nameClash(places.places, " app ")).toBe("Another place here has that name. Choose another.");
    expect(nameClash(places.places, "app", "a")).toBeNull();
  });
});
