import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

/**
 * Bots' pictures as files: `roster.json` keeps a reference (`{ kind: "image", file }`) and the picture
 * lives in `<crew>/avatars/<hash>.<ext>`. The window and every other reader still see the picture
 * as a data URL: it is put back when the roster is read. Files are named by their content and never
 * removed, so an older roster backup still finds its pictures.
 */

export const AVATAR_FOLDER = "avatars";
const FILE = /^[a-f0-9]{32}\.(png|jpeg|webp)$/;
const DATA_URL = /^data:image\/(png|jpeg|webp);base64,([A-Za-z0-9+/]+=*)$/;

type Raw = Record<string, unknown>;
const isRecord = (value: unknown): value is Raw => !!value && typeof value === "object" && !Array.isArray(value);

/** The bots of a roster about to be written, each picture moved to a file and replaced by its name. */
export async function avatarsToFiles<T>(root: string, bots: readonly T[]): Promise<T[]> {
  let made = false;
  return Promise.all(bots.map(async (bot) => {
    const avatar = isRecord(bot) ? bot.avatar : null;
    if (!isRecord(avatar) || avatar.kind !== "image" || typeof avatar.dataUrl !== "string") return bot;
    const match = DATA_URL.exec(avatar.dataUrl);
    if (!match) return bot;
    const bytes = Buffer.from(match[2]!, "base64");
    const name = `${createHash("sha256").update(bytes).digest("hex").slice(0, 32)}.${match[1]}`;
    const folder = join(root, AVATAR_FOLDER);
    if (!made) { await mkdir(folder, { recursive: true, mode: 0o700 }); made = true; }
    await writeFile(join(folder, name), bytes, { mode: 0o600, flag: "wx" }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
    const { dataUrl: _inline, ...rest } = avatar;
    return { ...bot, avatar: { ...rest, file: name } } as T;
  }));
}

/**
 * A saved roster with each picture reference read back into a data URL. A missing or unreadable file
 * leaves the bot on its initial, as a damaged picture always has.
 */
export async function avatarsFromFiles(root: string, saved: unknown): Promise<unknown> {
  if (!isRecord(saved) || !Array.isArray(saved.bots)) return saved;
  const bots = await Promise.all(saved.bots.map(async (bot: unknown) => {
    const avatar = isRecord(bot) ? bot.avatar : null;
    if (!isRecord(bot) || !isRecord(avatar) || avatar.kind !== "image" || typeof avatar.file !== "string") return bot;
    const match = FILE.exec(avatar.file);
    const bytes = match ? await readFile(join(root, AVATAR_FOLDER, avatar.file)).catch(() => null) : null;
    const { file: _file, ...rest } = avatar;
    return { ...bot, avatar: bytes ? { ...rest, dataUrl: `data:image/${match![1]};base64,${bytes.toString("base64")}` } : { kind: "initial" } };
  }));
  return { ...saved, bots };
}
