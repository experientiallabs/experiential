import { lstat, readdir, rm } from "node:fs/promises";
import { join, relative } from "node:path";
import type { CrewChat, CrewRoster } from "../../../shared.js";
import type { CrewWorkspace } from "../../crew-features/types.js";
import type { AutomationStore } from "./store.js";
import type { ReclaimItem, ReclaimReport } from "./types.js";

const DAY = 24 * 60 * 60_000;
const MAX_DEPTH = 4;
const MAX_ENTRIES = 200_000;

/**
 * Folders a tool can rebuild: dependency installs, virtual environments and caches. A folder name
 * alone is not enough where it is common (`target`, `venv`): it must sit beside what made it.
 */
async function kindOf(parent: string, name: string): Promise<string | null> {
  const has = async (file: string) => !!(await lstat(join(parent, file)).catch(() => null));
  switch (name) {
    case "node_modules": return "npm packages";
    case ".venv": return "Python environment";
    case "venv": return await has("venv/pyvenv.cfg") ? "Python environment" : null;
    case "__pycache__": case ".pytest_cache": case ".mypy_cache": case ".ruff_cache": return "Python cache";
    case ".gradle": return "Gradle cache";
    case ".turbo": case ".parcel-cache": return "build cache";
    case "target": return await has("Cargo.toml") ? "Rust build" : null;
    case ".next": return await has("next.config.js") || await has("next.config.mjs") || await has("next.config.ts") ? "Next.js build" : null;
    default: return null;
  }
}

/** The bytes under a folder, not following links; stops counting after `MAX_ENTRIES` entries. */
async function sizeOf(path: string, budget = { left: MAX_ENTRIES }): Promise<number> {
  let total = 0;
  const entries = await readdir(path, { withFileTypes: true }).catch(() => []);
  for (const entry of entries) {
    if (--budget.left < 0) break;
    const child = join(path, entry.name);
    if (entry.isDirectory()) total += await sizeOf(child, budget);
    else if (entry.isFile()) total += (await lstat(child).catch(() => null))?.size ?? 0;
  }
  return total;
}

/** Rebuildable folders inside a bot's folder, outermost only, without following links. */
export async function findReclaimable(root: string, depth = 0): Promise<{ path: string; kind: string; bytes: number }[]> {
  if (depth > MAX_DEPTH) return [];
  const found: { path: string; kind: string; bytes: number }[] = [];
  for (const entry of await readdir(root, { withFileTypes: true }).catch(() => [])) {
    if (!entry.isDirectory() || entry.name === ".git") continue;
    const path = join(root, entry.name);
    const kind = await kindOf(root, entry.name);
    if (kind) found.push({ path, kind, bytes: await sizeOf(path) });
    else found.push(...await findReclaimable(path, depth + 1));
  }
  return found;
}

/**
 * Idle reclaim: in a bot's or channel's PRIVATE folder that has not been used for `reclaimIdleDays`,
 * finds rebuildable folders; reports them, or deletes them in `auto` mode. Project folders are never
 * touched. The next run of that bot is told what was removed.
 */
export class Reclaimer {
  private timer?: ReturnType<typeof setInterval>;
  /** Chats told about the last reclaim, so each bot hears it once. */
  private told = new Set<string>();

  constructor(private readonly store: AutomationStore, private readonly host: {
    now(): number; roster(): CrewRoster; workspace(conversationId: string): Promise<CrewWorkspace>; working(conversationId: string): boolean; changed(): void;
  }) {}

  start(): void {
    const pass = () => { if (this.store.settings.reclaim !== "off") void this.run().catch(() => {}); };
    setTimeout(pass, 60_000).unref?.();
    this.timer = setInterval(pass, DAY);
    this.timer.unref?.();
  }
  close(): void { clearInterval(this.timer); }

  async run(remove?: boolean): Promise<ReclaimReport> {
    const now = this.host.now();
    const mode = this.store.settings.reclaim;
    const deleting = remove ?? mode === "auto";
    const roster = this.host.roster();
    const chats: { chat: CrewChat; conversationId: string }[] = [
      ...roster.bots.map((bot) => ({ chat: { kind: "bot" as const, id: bot.id }, conversationId: bot.conversationId })),
      ...roster.channels.map((channel) => ({ chat: { kind: "channel" as const, id: channel.id }, conversationId: channel.conversationId })),
    ];
    const items: ReclaimItem[] = [];
    let freedBytes = 0;
    for (const { chat, conversationId } of chats) {
      if (this.host.working(conversationId)) continue;
      const workspace = await this.host.workspace(conversationId).catch(() => null);
      if (!workspace?.private || now - workspace.updatedAt < this.store.settings.reclaimIdleDays * DAY) continue;
      for (const found of await findReclaimable(workspace.path)) {
        const item: ReclaimItem = { chat, path: relative(workspace.path, found.path), kind: found.kind, bytes: found.bytes };
        if (deleting) {
          await rm(found.path, { recursive: true, force: true });
          freedBytes += found.bytes;
        }
        items.push(item);
      }
    }
    this.store.reclaim = { at: now, mode: deleting ? "auto" : "report", items, freedBytes };
    if (deleting) this.told = new Set();
    await this.store.saveReclaim();
    this.host.changed();
    return this.store.reclaim;
  }

  /** One line for a bot's next run when its folder lost rebuildable folders; said once. */
  noteFor(chat: CrewChat): string | undefined {
    const report = this.store.reclaim;
    const key = `${chat.kind}:${chat.id}`;
    if (!report || report.mode !== "auto" || this.told.has(key)) return undefined;
    const mine = report.items.filter((item) => item.chat.kind === chat.kind && item.chat.id === chat.id);
    if (!mine.length) return undefined;
    this.told.add(key);
    return `While this chat was idle, the app freed space in your folder by removing ${mine.map((item) => `${item.path} (${item.kind})`).join(", ")}. Reinstall or rebuild them if you need them again.`;
  }
}
