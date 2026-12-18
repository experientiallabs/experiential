import { createHash, randomBytes } from "node:crypto";
import { mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { CapturedFrame, DisplayInfo } from "./types.js";

/** A saved picture of the screen: what the transcript, the Screen tab and point-and-ask show. */
export interface FrameRecord {
  id: string;
  conversationId: string;
  /** Which bot took it, or null for the user's own capture. */
  botId: string | null;
  at: number;
  width: number;
  height: number;
  mimeType: "image/png" | "image/jpeg";
  hash: string;
  /** What the frame shows: "Screenshot", "Click · Send", "Pointed at". */
  caption: string;
  /** The display it shows, so picture pixels map back to screen points. */
  display?: DisplayInfo;
}

const FRAME_ID = /^f-[a-z0-9]{6,16}-[a-f0-9]{8}$/;
const CONVERSATION_ID = /^[A-Za-z0-9-]{1,80}$/;
/** Frames kept per conversation; older ones are deleted as new ones arrive. */
export const FRAMES_PER_CONVERSATION = 120;

export const isFrameId = (value: unknown): value is string => typeof value === "string" && FRAME_ID.test(value);

/** Frames on disk, one folder per conversation, plus an index so the queue reads without decoding images. */
export class FrameStore {
  private readonly index = new Map<string, FrameRecord[]>();
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly root: string) {}

  private folder(conversationId: string): string {
    if (!CONVERSATION_ID.test(conversationId)) throw new Error("Unknown conversation.");
    return join(this.root, conversationId);
  }
  private async load(conversationId: string): Promise<FrameRecord[]> {
    const cached = this.index.get(conversationId);
    if (cached) return cached;
    let records: FrameRecord[] = [];
    try {
      const saved: unknown = JSON.parse(await readFile(join(this.folder(conversationId), "index.json"), "utf8"));
      if (Array.isArray(saved)) records = saved.filter((entry): entry is FrameRecord => entry && isFrameId(entry.id));
    } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") records = []; }
    this.index.set(conversationId, records);
    return records;
  }

  /** Saves a frame unless it shows exactly what the last one of this conversation showed. */
  async add(conversationId: string, botId: string | null, frame: CapturedFrame, caption: string): Promise<{ record: FrameRecord; unchanged: boolean }> {
    const records = await this.load(conversationId);
    const hash = createHash("sha256").update(frame.data).digest("hex").slice(0, 32);
    const last = records.at(-1);
    if (last && last.hash === hash) return { record: last, unchanged: true };
    const record: FrameRecord = {
      id: `f-${Date.now().toString(36)}-${randomBytes(4).toString("hex")}`, conversationId, botId, at: Date.now(),
      width: frame.width, height: frame.height, mimeType: frame.mimeType, hash, caption: caption.slice(0, 160),
      ...(frame.display ? { display: frame.display } : {}),
    };
    const folder = this.folder(conversationId);
    const run = this.writing.then(async () => {
      await mkdir(folder, { recursive: true, mode: 0o700 });
      await writeFile(join(folder, `${record.id}.${record.mimeType === "image/png" ? "png" : "jpg"}`), frame.data, { mode: 0o600 });
      records.push(record);
      const removed = records.splice(0, Math.max(0, records.length - FRAMES_PER_CONVERSATION));
      await Promise.all(removed.map((old) => rm(join(folder, `${old.id}.${old.mimeType === "image/png" ? "png" : "jpg"}`), { force: true })));
      await writeFile(join(folder, "index.json"), JSON.stringify(records), { mode: 0o600 });
    });
    this.writing = run.catch(() => {});
    await run;
    return { record, unchanged: false };
  }
  async list(conversationId: string): Promise<FrameRecord[]> { return [...await this.load(conversationId)]; }
  async latest(conversationId: string): Promise<FrameRecord | null> { return (await this.load(conversationId)).at(-1) ?? null; }
  async find(conversationId: string, id: string): Promise<FrameRecord | null> {
    if (!isFrameId(id)) return null;
    return (await this.load(conversationId)).find((entry) => entry.id === id) ?? null;
  }
  async read(record: FrameRecord): Promise<Buffer> {
    return readFile(join(this.folder(record.conversationId), `${record.id}.${record.mimeType === "image/png" ? "png" : "jpg"}`));
  }
  async dataUrl(record: FrameRecord): Promise<string> {
    return `data:${record.mimeType};base64,${(await this.read(record)).toString("base64")}`;
  }
  async remove(conversationId: string): Promise<void> {
    this.index.delete(conversationId);
    await this.writing;
    await rm(this.folder(conversationId), { recursive: true, force: true });
  }
  /** Conversations with saved frames, for cleanup. */
  async conversations(): Promise<string[]> {
    try { return (await readdir(this.root, { withFileTypes: true })).filter((entry) => entry.isDirectory()).map((entry) => entry.name); }
    catch { return []; }
  }
}
