import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { CrewPlaces } from "../../shared.js";
import { CrewPlacesStore, NAME_CLASH, type CrewPlacesHost } from "./places.js";

let root: string;
let chosen: (string | null)[];
let present: Set<string>;
let changes: CrewPlaces[];
let host: CrewPlacesHost;
let opened: CrewPlacesStore[];

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-places-"));
  chosen = []; changes = []; opened = [];
  present = new Set(["/work/app", "/home/me/app", "/work/site", "/work/site/"]);
  host = { chooseFolder: async () => chosen.shift() ?? null, exists: async (path) => present.has(path), changed: (places) => changes.push(places) };
});
afterEach(async () => { await Promise.all(opened.map((places) => places.flush())); await rm(root, { recursive: true, force: true }); });

async function store(): Promise<CrewPlacesStore> {
  const places = new CrewPlacesStore(root, host);
  opened.push(places);
  await places.load();
  return places;
}
const saved = async () => JSON.parse(await readFile(join(root, "places.json"), "utf8")) as { places: { path: string; name: string }[]; together: boolean };

describe("CrewPlacesStore", () => {
  it("starts with only the private place", async () => {
    const places = await store();
    expect(places.list()).toEqual({ places: [{ id: "private", kind: "private", path: null, name: "Private", color: null }], together: false });
  });

  it("adds a chosen folder named after it and saves it", async () => {
    const places = await store();
    chosen.push("/work/app/");
    const place = await places.add();
    expect(place).toMatchObject({ kind: "project", path: "/work/app", name: "app", color: null });
    await places.flush();
    expect((await saved()).places).toEqual([expect.objectContaining({ path: "/work/app", name: "app" })]);
    expect(changes.at(-1)?.places).toHaveLength(2);
  });

  it("returns the existing place for a folder already listed, and null on cancel", async () => {
    const places = await store();
    chosen.push("/work/app", "/work/app/");
    const first = await places.add();
    expect(await places.add()).toEqual(first);
    expect(places.list().places).toHaveLength(2);
    expect(await places.add()).toBeNull();
  });

  it("dedupes default names case-insensitively", async () => {
    const places = await store();
    chosen.push("/work/app", "/home/me/App", "/srv/private");
    await places.add();
    expect((await places.add())?.name).toBe("App 2");
    expect((await places.add())?.name).toBe("private 2");
  });

  it("renames and recolors, refusing a name another place has", async () => {
    const places = await store();
    chosen.push("/work/app", "/work/site");
    const app = (await places.add())!;
    await places.add();
    expect(places.save(app.id, { name: "  Main   app ", color: "teal" })).toMatchObject({ name: "Main app", color: "teal" });
    expect(() => places.save(app.id, { name: "SITE" })).toThrow(NAME_CLASH);
    expect(() => places.save(app.id, { name: "private" })).toThrow(NAME_CLASH);
    expect(() => places.save(app.id, { name: "  " })).toThrow("Give the place a name.");
    expect(places.save("private", { color: "blue" }).color).toBe("blue");
    expect(() => places.save("nope", { name: "x" })).toThrow();
  });

  it("removes project places but never the private one", async () => {
    const places = await store();
    chosen.push("/work/app");
    const app = (await places.add())!;
    expect(places.remove("private")).toBe(false);
    expect(places.remove(app.id)).toBe(true);
    expect(places.remove(app.id)).toBe(false);
    expect(places.list().places.map((place) => place.id)).toEqual(["private"]);
  });

  it("keeps the together flag", async () => {
    const places = await store();
    places.setTogether(true);
    await places.flush();
    expect((await store()).list().together).toBe(true);
  });

  it("finds the place of a folder, listing an unknown project on the fly", async () => {
    const places = await store();
    expect(places.placeOf({ kind: "private" }).id).toBe("private");
    const site = places.placeOf({ kind: "project", path: "/work/site/" });
    expect(site).toMatchObject({ path: "/work/site", name: "site" });
    expect(places.placeOf({ kind: "project", path: "/work/site" }).id).toBe(site.id);
    await places.flush();
    expect((await saved()).places).toHaveLength(1);
  });

  it("marks places whose folder is missing", async () => {
    const places = await store();
    chosen.push("/work/app");
    const app = (await places.add())!;
    present.delete("/work/app");
    const listed = await places.check();
    expect(listed.places.find((place) => place.id === app.id)).toMatchObject({ missing: true });
    expect(changes.at(-1)?.places.find((place) => place.id === app.id)).toMatchObject({ missing: true });
  });

  it("reloads saved places and skips damaged entries", async () => {
    await writeFile(join(root, "places.json"), JSON.stringify({
      places: [
        { id: "6f1c2b8e-1d2a-4c3b-9e8f-0a1b2c3d4e5f", path: "/work/app", name: "App", color: "rose" },
        { id: "bad", path: "/x", name: "x", color: null },
        { id: "7f1c2b8e-1d2a-4c3b-9e8f-0a1b2c3d4e5f", path: "/work/app/", name: "Dup", color: null },
        { id: "8f1c2b8e-1d2a-4c3b-9e8f-0a1b2c3d4e5f", path: "/work/site", name: "app", color: "purple" },
      ],
      together: true,
    }));
    const listed = (await store()).list();
    expect(listed.together).toBe(true);
    expect(listed.places.slice(1).map((place) => [place.name, place.color])).toEqual([["App", "rose"], ["app 2", null]]);
  });

  it("starts empty from a damaged file", async () => {
    await writeFile(join(root, "places.json"), "{not json");
    expect((await store()).list().places).toHaveLength(1);
  });
});
