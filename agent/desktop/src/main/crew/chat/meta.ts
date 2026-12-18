import { mkdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { emptyMeta } from "../../../crew-chat-branches.js";
import type { ConversationMeta } from "../../../crew-chat-types.js";
import { checkedId, writeJson } from "../../storage.js";

/** Where each run sits in the model's transcript: the entry it continued from and its last entry. */
export interface RunSession { base?: string | null; leaf?: string | null }
interface Saved { version: 1; meta: ConversationMeta; session: Record<string, RunSession> }

/** One file per conversation, changed one at a time. */
export class ConversationMetaStore {
  private readonly cache = new Map<string, Saved>();
  private readonly chains = new Map<string, Promise<unknown>>();
  constructor(private readonly root: string) {}

  private path(id: string): string { return join(this.root, `meta-${checkedId(id)}.json`); }

  private async load(id: string): Promise<Saved> {
    const cached = this.cache.get(id);
    if (cached) return cached;
    let saved: Saved = { version: 1, meta: emptyMeta(), session: {} };
    try {
      const value = JSON.parse(await readFile(this.path(id), "utf8")) as Partial<Saved>;
      if (value && value.version === 1 && value.meta && value.session) saved = { version: 1, meta: { ...emptyMeta(), ...value.meta }, session: value.session };
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT" && !(error instanceof SyntaxError)) throw error;
    }
    this.cache.set(id, saved);
    return saved;
  }

  async read(id: string): Promise<{ meta: ConversationMeta; session: Record<string, RunSession> }> {
    // A failed change already told its caller; reads still see the last saved record.
    await this.chains.get(id)?.catch(() => {});
    return structuredClone(await this.load(id));
  }

  /** Changes one conversation's record and saves it; changes of one conversation never interleave. */
  change<T>(id: string, action: (saved: { meta: ConversationMeta; session: Record<string, RunSession> }) => T | Promise<T>): Promise<T> {
    const previous = this.chains.get(id) ?? Promise.resolve();
    const result = previous.catch(() => {}).then(async () => {
      const current = await this.load(id);
      const draft = structuredClone(current);
      const value = await action(draft);
      await mkdir(this.root, { recursive: true, mode: 0o700 });
      await writeJson(this.path(id), { version: 1, meta: draft.meta, session: draft.session });
      this.cache.set(id, { ...draft, version: 1 });
      return value;
    });
    this.chains.set(id, result);
    return result;
  }

  forget(id: string): void { this.cache.delete(id); }
  pathOf(id: string): string { return this.path(id); }
}
