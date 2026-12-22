import { expect, it } from "vitest";
import type { CrewBot, SkillDraft } from "../../shared.js";
import { testServices } from "../crew-features/services.js";
import { buildCrewFile } from "./share-build.js";

it("a bot's export carries the shared library skills it uses after its own, never one it has turned off", async () => {
  const own: SkillDraft = { name: "release-notes", description: "Write release notes.", instructions: "Sum up." };
  const library: SkillDraft[] = [{ name: "house-style", description: "Our writing style.", instructions: "Short." }, { name: "release-notes", description: "Shared copy.", instructions: "Other." }];
  const nova = { id: "b1", name: "Nova", role: "Writer", personality: "", color: "green", model: "experiential-large", conversationId: "c1" } as CrewBot;
  const app = testServices({
    conversation: () => ({ connectors: [] }) as never,
    skills: {
      list: async () => [{ name: own.name, scope: "chat", description: own.description }, ...library.map((skill) => ({ name: skill.name, scope: "app" as const, description: skill.description }))],
      read: async (_id, ref) => ref.scope === "chat" ? own : library.find((skill) => skill.name === ref.name)!,
      add: async () => {}, remove: async () => {},
      // The run filter took nothing off; a skill the bot turned off would be missing here.
      shared: async () => library.map((skill) => ({ name: skill.name, scope: "app" as const, description: skill.description })),
    },
  });
  const { file } = await buildCrewFile({ kind: "bot", id: "b1" }, { bots: [nova], channels: [] }, app);
  expect(file.bots[0]!.skills.map((skill) => [skill.name, skill.description])).toEqual([["release-notes", "Write release notes."], ["house-style", "Our writing style."]]);
});
