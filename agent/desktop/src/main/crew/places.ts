import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { basename, join, resolve, sep } from "node:path";
import { crewColors, type CrewColor, type CrewFolder, type CrewPlace, type CrewPlaces } from "../../shared.js";
import { writeJson } from "../storage.js";

/** The parts of the app the places store uses. Injected so it can be tested without Electron. */
export interface CrewPlacesHost {
  /** The folder the person chose in the system dialog, or null when they cancel. */
  chooseFolder(): Promise<string | null>;
  exists(path: string): Promise<boolean>;
  /** The places changed (added, renamed, recolored, removed, together, a folder went missing). */
  changed(places: CrewPlaces): void;
}

/** A place as the store lists it: `missing` when its folder is not on this computer any more. */
export type CrewListedPlace = CrewPlace & { missing?: true };

export const PRIVATE_PLACE_ID = "private";
export const MAX_PLACE_NAME = 80;
export const NAME_CLASH = "Another place here has that name. Choose another.";
const ID = /^[a-f\d]{8}-[a-f\d]{4}-[a-f\d]{4}-[a-f\d]{4}-[a-f\d]{12}$/;

interface Saved { places: { id: string; path: string; name: string; color: CrewColor | null }[]; together: boolean; private: { name: string; color: CrewColor | null } }

/** One spelling per folder: absolute, without a trailing separator. */
export function placePath(path: string): string {
  const absolute = resolve(path);
  return absolute.length > 1 && absolute.endsWith(sep) ? absolute.slice(0, -1) : absolute;
}

const isColor = (value: unknown): value is CrewColor | null => value === null || crewColors.includes(value as CrewColor);
const cleanName = (value: unknown) => typeof value === "string" ? value.replace(/\s+/g, " ").trim().slice(0, MAX_PLACE_NAME) : "";

/**
 * The folders on this computer where bots work: the private place (each bot's own folder, the
 * app's) and every project folder the person added. Saved in `<root>/places.json`; removing a
 * place forgets it and never touches its files.
 */
export class CrewPlacesStore {
  private saved: Saved = { places: [], together: false, private: { name: "Private", color: null } };
  private missing = new Set<string>();
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly root: string, private readonly host: CrewPlacesHost) {}

  async load(): Promise<void> {
    try {
      const raw = JSON.parse(await readFile(join(this.root, "places.json"), "utf8")) as Partial<Saved>;
      const seen = new Set<string>();
      const names = new Set<string>();
      const privateName = cleanName(raw.private?.name) || "Private";
      names.add(privateName.toLowerCase());
      this.saved.private = { name: privateName, color: isColor(raw.private?.color) ? raw.private.color : null };
      for (const entry of Array.isArray(raw.places) ? raw.places : []) {
        if (!entry || typeof entry.id !== "string" || !ID.test(entry.id) || typeof entry.path !== "string" || !entry.path) continue;
        const path = placePath(entry.path);
        if (seen.has(path)) continue;
        const name = this.freeName(cleanName(entry.name) || basename(path) || path, names);
        seen.add(path); names.add(name.toLowerCase());
        this.saved.places.push({ id: entry.id, path, name, color: isColor(entry.color) ? entry.color : null });
      }
      this.saved.together = raw.together === true;
    } catch { /* No saved places, or a damaged file: only the private place. */ }
    await this.check(false);
  }

  list(): CrewPlaces {
    const projects: CrewListedPlace[] = this.saved.places.map((place) => ({ ...place, kind: "project" as const, ...(this.missing.has(place.id) ? { missing: true as const } : {}) }));
    return { places: [{ id: PRIVATE_PLACE_ID, kind: "private", path: null, ...this.saved.private }, ...projects], together: this.saved.together };
  }

  /** Rechecks which folders are missing; tells the window when that changed. */
  async check(notify = true): Promise<CrewPlaces> {
    const missing = new Set<string>();
    await Promise.all(this.saved.places.map(async (place) => { if (!await this.host.exists(place.path).catch(() => false)) missing.add(place.id); }));
    const changed = missing.size !== this.missing.size || [...missing].some((id) => !this.missing.has(id));
    this.missing = missing;
    if (changed && notify) this.host.changed(this.list());
    return this.list();
  }

  /** Asks for a folder and lists it; a folder already listed returns its place. Null when cancelled. */
  async add(): Promise<CrewPlace | null> {
    const chosen = await this.host.chooseFolder();
    if (!chosen) return null;
    return this.listPath(placePath(chosen), true);
  }

  save(id: string, change: { name?: string; color?: CrewColor | null }): CrewPlace {
    const target = id === PRIVATE_PLACE_ID ? this.saved.private : this.saved.places.find((place) => place.id === id);
    if (!target) throw new Error("That place is no longer on your list.");
    if (change.color !== undefined && !isColor(change.color)) throw new Error("Choose one of the colors.");
    if (change.name !== undefined) {
      const name = cleanName(change.name);
      if (!name) throw new Error("Give the place a name.");
      if (this.list().places.some((place) => place.id !== id && place.name.toLowerCase() === name.toLowerCase())) throw new Error(NAME_CLASH);
      target.name = name;
    }
    if (change.color !== undefined) target.color = change.color;
    void this.write();
    return this.find(id);
  }

  /** Forgets a project folder; its files stay. The private place cannot go. */
  remove(id: string): boolean {
    const index = this.saved.places.findIndex((place) => place.id === id);
    if (id === PRIVATE_PLACE_ID || index < 0) return false;
    this.saved.places.splice(index, 1);
    this.missing.delete(id);
    void this.write();
    return true;
  }

  setTogether(together: boolean): void {
    if (this.saved.together === together) return;
    this.saved.together = together;
    void this.write();
  }

  /** The place a bot's or channel's folder belongs to. A project folder not on the list is added. */
  placeOf(folder: CrewFolder): CrewPlace {
    if (folder.kind === "private") return this.find(PRIVATE_PLACE_ID);
    return this.listPath(placePath(folder.path), false);
  }

  private listPath(path: string, check: boolean): CrewPlace {
    const listed = this.saved.places.find((place) => place.path === path);
    if (listed) return this.find(listed.id);
    const names = new Set(this.list().places.map((place) => place.name.toLowerCase()));
    const place = { id: randomUUID(), path, name: this.freeName(basename(path) || path, names), color: null };
    this.saved.places.push(place);
    void this.write();
    if (check) void this.check();
    return this.find(place.id);
  }

  private find(id: string): CrewPlace {
    const place = this.list().places.find((entry) => entry.id === id);
    if (!place) throw new Error("That place is no longer on your list.");
    return place;
  }

  /** `name`, or `name 2`, `name 3`... when another place has it (any case). */
  private freeName(name: string, taken: ReadonlySet<string>): string {
    const base = name.slice(0, MAX_PLACE_NAME);
    if (!taken.has(base.toLowerCase())) return base;
    for (let n = 2; ; n += 1) {
      const next = `${base.slice(0, MAX_PLACE_NAME - String(n).length - 1)} ${n}`;
      if (!taken.has(next.toLowerCase())) return next;
    }
  }

  private write(): Promise<void> {
    this.host.changed(this.list());
    const snapshot = structuredClone(this.saved);
    const write = this.writing.then(() => writeJson(join(this.root, "places.json"), snapshot));
    this.writing = write.catch(() => {});
    return write;
  }

  /** Resolves once every change so far is on disk. */
  flush(): Promise<unknown> { return this.writing; }
}
