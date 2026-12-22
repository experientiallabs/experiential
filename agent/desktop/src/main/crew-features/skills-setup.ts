import type { SkillDraft } from "../../shared.js";
import type { CrewSetupParts } from "../setup/crew-sinks.js";
import type { SkillsService } from "./skills-service.js";

/**
 * The skills part of a setup import and export (main/setup): an imported skill lands OFF and
 * unreviewed, like every other import here, in a bot's own skills or the shared library.
 */
export function setupSkills(service: SkillsService): CrewSetupParts["skills"] {
  return {
    addOff: (draft, { botId, replace, source }) => service.store.mutate("Import", async () => {
      const place = service.store.writable(botId ? `bot:${botId}` : "library");
      const name = replace ? draft.name : await service.store.freeName(place, draft.name);
      await service.store.put(place, name, { draft: { ...draft, name }, on: false });
      service.store.setMeta(place, name, { origin: "imported", reviewed: false, source, at: Date.now() });
      return name;
    }),
    all: async () => {
      const found: { botId?: string; draft: SkillDraft }[] = [];
      for (const place of service.store.places()) {
        const botId = place.kind === "chat" && place.id.startsWith("bot:") ? place.id.slice(4) : undefined;
        if (place.kind === "chat" && !botId) continue;
        for (const stored of (await service.store.entries(place)).values()) found.push({ ...(botId ? { botId } : {}), draft: stored.draft });
      }
      return found;
    },
  };
}
