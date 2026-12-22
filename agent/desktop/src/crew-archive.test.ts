import { describe, expect, it } from "vitest";
import { archiveRefusal } from "./crew-archive.js";

const bot = (id: string, archivedAt: number | null = null) => ({ id, archivedAt });
describe("archiveRefusal", () => {
  it("refuses a channel's lead, naming its channels", () => {
    expect(archiveRefusal({ bots: [bot("a"), bot("b")], channels: [{ name: "Launch", leadId: "a" }] }, "a")).toEqual({ kind: "leads", channels: ["Launch"] });
  });
  it("refuses the last active bot and allows any other", () => {
    const roster = { bots: [bot("a"), bot("b", 1)], channels: [] };
    expect(archiveRefusal(roster, "a")).toEqual({ kind: "last" });
    expect(archiveRefusal({ bots: [bot("a"), bot("b")], channels: [] }, "a")).toBeNull();
  });
});
