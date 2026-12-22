/**
 * Per-bot caches the app can clear without losing anything the person made: features register the
 * kinds they keep (screenshots from computer use, screen recordings). Diagnostics lists each bot's
 * size per kind and clears one, refused while that bot works.
 */
export interface CacheKind {
  /** Lowercase id; the window's label is `caches.kind.<id>`. */
  id: string;
  /** Bytes kept for these conversations. */
  size(conversationIds: readonly string[]): Promise<number>;
  clear(conversationIds: readonly string[]): Promise<void>;
}

const kinds = new Map<string, CacheKind>();
export function registerCacheKind(kind: CacheKind): void { kinds.set(kind.id, kind); }
export function cacheKinds(): CacheKind[] { return [...kinds.values()]; }

/** The bytes in a folder and everything under it; 0 when it does not exist. */
export async function folderBytes(path: string): Promise<number> {
  const { readdir, stat } = await import("node:fs/promises");
  const { join } = await import("node:path");
  let total = 0;
  const walk = async (dir: string): Promise<void> => {
    for (const entry of await readdir(dir, { withFileTypes: true }).catch(() => [])) {
      const child = join(dir, entry.name);
      if (entry.isDirectory()) await walk(child);
      else if (entry.isFile()) total += (await stat(child).catch(() => null))?.size ?? 0;
    }
  };
  await walk(path);
  return total;
}
