import { appendFile, mkdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { FrameStore, type FrameRecord } from "../computer/frames.js";

/** One browser step of a chat, as a line of its steps.jsonl. */
export interface StepLine { at: number; botId: string; tool: string; url: string; summary: string; frameId: string | null }

const CONVERSATION_ID = /^[A-Za-z0-9-]{1,80}$/;
/** steps.jsonl stops growing past this; pictures are capped by the frame store. */
const MAX_LOG_BYTES = 50 * 1024 * 1024;

/** A chat's browser steps: a picture per action and a log line, under the feature's data folder. */
export class StepEvidence {
  readonly frames: FrameStore;
  constructor(private readonly root: string) { this.frames = new FrameStore(join(root, "frames")); }

  private log(conversationId: string): string {
    if (!CONVERSATION_ID.test(conversationId)) throw new Error("Unknown conversation.");
    return join(this.root, "logs", `${conversationId}.jsonl`);
  }
  async record(conversationId: string, line: Omit<StepLine, "at" | "frameId">, picture: { data: Buffer; width: number; height: number } | null, caption: string): Promise<FrameRecord | null> {
    let record: FrameRecord | null = null;
    if (picture) record = (await this.frames.add(conversationId, line.botId, { ...picture, mimeType: "image/jpeg" }, caption)).record;
    const path = this.log(conversationId);
    await mkdir(join(this.root, "logs"), { recursive: true, mode: 0o700 });
    const size = await stat(path).then((info) => info.size, () => 0);
    if (size < MAX_LOG_BYTES) await appendFile(path, `${JSON.stringify({ at: Date.now(), ...line, url: line.url.slice(0, 2000), summary: line.summary.slice(0, 500), frameId: record?.id ?? null } satisfies StepLine)}\n`, { mode: 0o600 });
    return record;
  }
  async lines(conversationId: string): Promise<string> { return readFile(this.log(conversationId), "utf8").catch(() => ""); }
  async remove(conversationId: string): Promise<void> {
    await rm(this.log(conversationId), { force: true });
    await this.frames.remove(conversationId);
  }
  /** Writes the chat's steps (steps.jsonl and every picture) as a tar archive. */
  async exportTar(conversationId: string, destination: string): Promise<void> {
    const files: { name: string; data: Buffer }[] = [{ name: "steps.jsonl", data: Buffer.from(await this.lines(conversationId)) }];
    for (const record of await this.frames.list(conversationId)) {
      files.push({ name: `${record.id}.${record.mimeType === "image/png" ? "png" : "jpg"}`, data: await this.frames.read(record) });
    }
    await writeFile(destination, tarArchive(files), { mode: 0o600 });
  }
}

/** A plain ustar archive of regular files (names under 100 bytes). */
export function tarArchive(files: readonly { name: string; data: Buffer }[]): Buffer {
  const blocks: Buffer[] = [];
  for (const file of files) {
    const header = Buffer.alloc(512);
    const field = (value: string, offset: number, length: number) => header.write(value, offset, length, "utf8");
    const octal = (value: number, offset: number, length: number) => field(value.toString(8).padStart(length - 1, "0"), offset, length - 1);
    field(file.name.slice(0, 99), 0, 100);
    octal(0o600, 100, 8);
    octal(0, 108, 8);
    octal(0, 116, 8);
    octal(file.data.length, 124, 12);
    octal(Math.floor(Date.now() / 1000), 136, 12);
    header.fill(0x20, 148, 156);
    field("0", 156, 1);
    field("ustar", 257, 6);
    field("00", 263, 2);
    let sum = 0;
    for (const byte of header) sum += byte;
    field(`${sum.toString(8).padStart(6, "0")}\0 `, 148, 8);
    blocks.push(header, file.data, Buffer.alloc((512 - (file.data.length % 512)) % 512));
  }
  blocks.push(Buffer.alloc(1024));
  return Buffer.concat(blocks);
}
