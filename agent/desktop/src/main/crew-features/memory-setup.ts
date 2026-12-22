import type { CrewSetupParts } from "../setup/crew-sinks.js";
import { ABOUT_FILE, MEMORY_FILE } from "./memory-ops.js";
import { topicSlug, type ChangeBy, type MemoryStore } from "./memory-store.js";

/**
 * The memory part of a setup import and export (main/setup): writes go through the memory store, so
 * they are redacted, capped, journaled and can be undone like any other change. An import adds to a
 * bot's memory (its notes after what is there) unless the person chose Replace.
 */
const IMPORT: ChangeBy = { who: "Import", source: "panel" };
const joined = (current: string | null, text: string) => current?.trim() ? `${current.trimEnd()}\n\n${text.trim()}\n` : `${text.trim()}\n`;

export function setupMemory(store: MemoryStore): CrewSetupParts["memory"] {
  return {
    write: async (botId, memory, replace) => {
      const owner = { kind: "bot" as const, id: botId };
      if (memory.main.trim()) await store.update(owner, MEMORY_FILE, IMPORT, (current) => replace ? `${memory.main.trim()}\n` : joined(current, memory.main));
      for (const topic of memory.topics) {
        const slug = topicSlug(topic.name);
        if (!slug) continue;
        await store.update(owner, `topics/${slug}.md`, IMPORT, (current) => replace ? `${topic.text.trim()}\n` : joined(current, topic.text));
      }
    },
    read: async (botId) => {
      const owner = { kind: "bot" as const, id: botId };
      const main = (await store.read(owner, MEMORY_FILE)).text;
      const topics = await Promise.all((await store.list(owner, "topics")).map(async (file) => ({ name: file.name, text: (await store.read(owner, file.path)).text })));
      return main.trim() || topics.length ? { main, topics } : null;
    },
    appendAbout: async (text) => { await store.update({ kind: "person" }, ABOUT_FILE, IMPORT, (current) => joined(current, text)); },
    readAbout: async () => (await store.read({ kind: "person" }, ABOUT_FILE)).text,
  };
}
