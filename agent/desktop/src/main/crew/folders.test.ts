import { describe, expect, it } from "vitest";
import type { CrewBot } from "../../shared.js";
import type { CrewRosterStore } from "../crew.js";
import { CrewFolders, type FolderHost } from "./folders.js";

function setup(ids: string[]) {
  const bot = { id: "b", folders: ids.map((id) => ({ id, name: id, icon: "x" })), threadMeta: {} } as unknown as CrewBot;
  const roster = { updateBot: async (_id: string, change: (bot: CrewBot) => void) => { change(bot); } } as unknown as CrewRosterStore;
  const folders = new CrewFolders({ roster } as unknown as FolderHost);
  return { folders, order: () => bot.folders.map((folder) => folder.id) };
}

describe("thread folder order (N-152)", () => {
  it("moves a folder one place (Move up/down) or to where a drag dropped it, clamped to the list", async () => {
    const { folders, order } = setup(["a", "b", "c", "d"]);
    await folders.moveFolder("b", "a", 1);
    expect(order()).toEqual(["b", "a", "c", "d"]);
    await folders.moveFolder("b", "d", -3);
    expect(order()).toEqual(["d", "b", "a", "c"]);
    await folders.moveFolder("b", "b", 10);
    expect(order()).toEqual(["d", "a", "c", "b"]);
    await expect(folders.moveFolder("b", "a", 0)).rejects.toThrow(/Invalid move/);
    await expect(folders.moveFolder("b", "a", 1.5)).rejects.toThrow(/Invalid move/);
  });
});
