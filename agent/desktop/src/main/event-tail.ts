import { open } from "node:fs/promises";
import { StringDecoder } from "node:string_decoder";
import { parseRunEvent, type RunEvent } from "../../../src/runner/protocol.js";

/** Incremental UTF-8 reader. A partial write is held until its newline arrives. */
export class EventTail {
  private offset = 0;
  private pending = "";
  private decoder = new StringDecoder("utf8");
  lastSeq = 0;
  ended = false;
  constructor(readonly path: string) {}
  async read(): Promise<RunEvent[]> {
    const file = await open(this.path, "r").catch((error: NodeJS.ErrnoException) => {
      if (error.code === "ENOENT") return null;
      throw error;
    });
    if (!file) return [];
    const events: RunEvent[] = [];
    try {
      const buffer = Buffer.alloc(256 * 1024);
      for (;;) {
        const { bytesRead } = await file.read(buffer, 0, buffer.length, this.offset);
        if (!bytesRead) break;
        this.offset += bytesRead;
        this.pending += this.decoder.write(buffer.subarray(0, bytesRead));
        const lines = this.pending.split("\n");
        this.pending = lines.pop() ?? "";
        if (this.pending.length > 2 * 1024 * 1024) throw new Error("An agent event exceeded the display limit.");
        for (const line of lines) {
          const event = parseRunEvent(line);
          if (event && event.seq > this.lastSeq) {
            this.lastSeq = event.seq;
            this.ended ||= event.type === "run_end";
            events.push(event);
          }
        }
      }
    } finally { await file.close(); }
    return events;
  }
}
