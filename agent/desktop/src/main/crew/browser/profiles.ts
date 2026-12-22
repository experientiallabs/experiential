import { randomBytes } from "node:crypto";
import { rm } from "node:fs/promises";
import { join } from "node:path";
import type { CrewBot } from "../../../shared.js";
import { BOT_BROWSER, MAX_PROFILE_NAME, MAX_SHARED_PROFILES, type BotBrowserExtension, type ProfileChoice, type SharedProfile } from "./api.js";

const SAFE_ID = /^[A-Za-z0-9-]{1,80}$/;
const PROFILE_ID = /^p-[a-z0-9]{8,16}$/;

export const isSharedProfileId = (value: unknown): value is SharedProfile["id"] => typeof value === "string" && PROFILE_ID.test(value);
export const isProfileChoice = (value: unknown): value is ProfileChoice => value === "own" || value === "temporary" || value === "chrome" || isSharedProfileId(value);

/** A bot's browser setting: off unless the user turned it on; its own profile by default. */
export function extensionOf(bot: CrewBot | undefined): BotBrowserExtension {
  const saved = bot?.extensions[BOT_BROWSER] as Partial<BotBrowserExtension> | undefined;
  return { enabled: saved?.enabled === true, profile: isProfileChoice(saved?.profile) ? saved.profile : "own", ...(saved?.extensions === true ? { extensions: true } : {}), ...(saved?.recordSteps === false ? { recordSteps: false } : {}) };
}

/** Rewrites a saved extension into the current shape. */
export function migrateExtension(value: unknown): unknown {
  if (!value || typeof value !== "object") return undefined;
  const saved = value as Partial<BotBrowserExtension>;
  return { enabled: saved.enabled === true, profile: isProfileChoice(saved.profile) ? saved.profile : "own", ...(saved.extensions === true ? { extensions: true } : {}), ...(saved.recordSteps === false ? { recordSteps: false } : {}) } satisfies BotBrowserExtension;
}

/**
 * Which browser instance a bot uses, as a key: `bot-<id>` (its own), `tmp-<id>` (temporary) or the
 * shared profile's id. Null for the user's own Chrome, which is not a built-in browser.
 */
export function browserKey(botId: string, profile: ProfileChoice, profiles: readonly SharedProfile[]): string | null {
  if (!SAFE_ID.test(botId)) throw new Error("Unknown bot.");
  switch (profile) {
    case "chrome": return null;
    case "own": return `bot-${botId}`;
    case "temporary": return `tmp-${botId}`;
    default: return profiles.some((entry) => entry.id === profile) ? profile : `bot-${botId}`;
  }
}

export function checkName(value: unknown): string {
  const name = typeof value === "string" ? value.replace(/\s+/g, " ").trim() : "";
  if (!name) throw new Error("Name the profile.");
  if ([...name].length > MAX_PROFILE_NAME) throw new Error(`Keep the name to ${MAX_PROFILE_NAME} characters.`);
  return name;
}

interface Saved { profiles: SharedProfile[]; visited: Record<string, string[]> }

/** Shared profiles and the sites each browser visited (to tell first-party sign-ins from third-party cookies). */
export class ProfileStore {
  private data: Saved = { profiles: [], visited: {} };
  private saving: Promise<void> = Promise.resolve();
  constructor(private readonly root: string, private readonly read: () => Promise<Saved | null>, private readonly write: (value: Saved) => Promise<void>) {}

  async load(): Promise<void> {
    const saved = await this.read();
    const profiles = Array.isArray(saved?.profiles) ? saved.profiles.filter((entry) => isSharedProfileId(entry?.id) && typeof entry.name === "string") : [];
    const visited = saved?.visited && typeof saved.visited === "object" ? saved.visited : {};
    this.data = { profiles, visited };
  }
  private save(): Promise<void> {
    const snapshot = structuredClone(this.data);
    this.saving = this.saving.then(() => this.write(snapshot), () => this.write(snapshot));
    return this.saving;
  }
  list(): SharedProfile[] { return [...this.data.profiles]; }
  find(id: string): SharedProfile | undefined { return this.data.profiles.find((entry) => entry.id === id); }
  /** The profile folder (Chrome's user data directory) of a browser key. */
  folder(key: string): string {
    if (!/^(bot|tmp)-[A-Za-z0-9-]{1,80}$/.test(key) && !PROFILE_ID.test(key)) throw new Error("Unknown browser profile.");
    return join(this.root, key.startsWith("tmp-") ? "temporary" : "profiles", key);
  }

  async create(name: unknown): Promise<SharedProfile> {
    const checked = checkName(name);
    if (this.data.profiles.length >= MAX_SHARED_PROFILES) throw new Error(`You can keep up to ${MAX_SHARED_PROFILES} shared profiles.`);
    if (this.data.profiles.some((entry) => entry.name.toLowerCase() === checked.toLowerCase())) throw new Error("Another profile has this name.");
    const profile: SharedProfile = { id: `p-${randomBytes(6).toString("hex")}`, name: checked, createdAt: Date.now() };
    this.data.profiles.push(profile);
    await this.save();
    return profile;
  }
  async rename(id: unknown, name: unknown): Promise<void> {
    const profile = typeof id === "string" ? this.find(id) : undefined;
    if (!profile) throw new Error("This profile no longer exists.");
    const checked = checkName(name);
    if (this.data.profiles.some((entry) => entry !== profile && entry.name.toLowerCase() === checked.toLowerCase())) throw new Error("Another profile has this name.");
    profile.name = checked;
    await this.save();
  }
  /** Removes a profile and erases its folder (its sign-ins and browsing data). */
  async remove(id: string): Promise<void> {
    if (!this.find(id)) throw new Error("This profile no longer exists.");
    this.data.profiles = this.data.profiles.filter((entry) => entry.id !== id);
    delete this.data.visited[id];
    await this.save();
    await rm(this.folder(id), { recursive: true, force: true });
  }
  /** Erases a browser key's folder and what it visited (a removed bot's own profile, a closed temporary one). */
  async erase(key: string): Promise<void> {
    delete this.data.visited[key];
    await this.save();
    await rm(this.folder(key), { recursive: true, force: true });
  }

  /** Records a site opened as a page (not as an embed) in a browser. */
  visited(key: string, site: string): void {
    const list = this.data.visited[key] ?? [];
    if (list.includes(site)) return;
    list.push(site);
    this.data.visited[key] = list.slice(-500);
    void this.save().catch(() => {});
  }
  sitesVisited(key: string): ReadonlySet<string> { return new Set(this.data.visited[key] ?? []); }
  forget(key: string, site: string | null): void {
    if (site === null) delete this.data.visited[key];
    else this.data.visited[key] = (this.data.visited[key] ?? []).filter((entry) => entry !== site);
    void this.save().catch(() => {});
  }
}
