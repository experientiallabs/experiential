import { readFile } from "node:fs/promises";
import { writeTextAtomic } from "../crew-features/knowledge-io.js";
import { scrubSecrets } from "../../../../src/runner/secret-scrub.js";

/**
 * The classic app's two small stores a setup import writes to: "Your instructions" (standing
 * instructions every classic chat runs with) and the shared skills switched off (an imported skill
 * lands off until the person turns it on in Skills).
 */
export const INSTRUCTIONS_MAX = 50_000;

export class StandingInstructions {
  private cache: string | null = null;
  constructor(private readonly path: string) {}

  async read(): Promise<string> {
    if (this.cache === null) this.cache = await readFile(this.path, "utf8").catch(() => "");
    return this.cache;
  }

  async write(value: unknown): Promise<string> {
    if (typeof value !== "string") throw new Error("Write your instructions as text.");
    const text = scrubSecrets(value.replace(/\r\n?/g, "\n")).text.trim();
    if (text.length > INSTRUCTIONS_MAX) throw new Error(`Instructions are at most ${INSTRUCTIONS_MAX.toLocaleString("en-US")} characters.`);
    await writeTextAtomic(this.path, text ? `${text}\n` : "");
    this.cache = text ? `${text}\n` : "";
    return this.cache;
  }

  /** Adds a section after what is there, under a heading naming where it came from. */
  async append(text: string, origin: string): Promise<void> {
    const current = (await this.read()).trimEnd();
    const section = origin ? `## ${origin}\n\n${text.trim()}` : text.trim();
    await this.write(current ? `${current}\n\n${section}` : section);
  }
}

export class OffSkills {
  private names: Set<string> | null = null;
  constructor(private readonly path: string) {}

  async list(): Promise<Set<string>> {
    if (!this.names) {
      try { this.names = new Set((JSON.parse(await readFile(this.path, "utf8")) as { off?: unknown }).off as string[]); }
      catch { this.names = new Set(); }
      for (const name of this.names) if (typeof name !== "string") this.names.delete(name);
    }
    return this.names;
  }

  async set(name: unknown, on: unknown): Promise<string[]> {
    if (typeof name !== "string" || !name || typeof on !== "boolean") throw new Error("Choose a skill and on or off.");
    const names = await this.list();
    if (on) names.delete(name); else names.add(name);
    await writeTextAtomic(this.path, JSON.stringify({ off: [...names].sort() }));
    return [...names].sort();
  }
}
