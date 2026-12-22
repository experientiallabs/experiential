import { describe, expect, it } from "vitest";
import { makeZip } from "../../crew-features/files.fixture.js";
import { readZip } from "../../crew-features/files-docs.js";
import { accountExportBundle } from "./account-exports.js";

describe("account data exports", () => {
  it("brings a Claude export's memory and projects, never its conversations", () => {
    const zip = readZip(makeZip({
      "data-1/conversations.json": JSON.stringify([{ name: "chat", chat_messages: [{ text: "PRIVATE CHAT TEXT" }] }]),
      "data-1/users.json": JSON.stringify([{ email_address: "me@example.com" }]),
      "data-1/memories.json": JSON.stringify([{ conversations_memory: "Runs a bakery. Token ghp_abcdefghijklmnopqrstuvwxyz0123456789", project_memories: { p1: "Launch is in May." } }]),
      "data-1/projects.json": JSON.stringify([{ uuid: "p1", name: "Launch", description: "Spring launch\nmore", prompt_template: "Plan the launch." }, { uuid: "p2", name: "Empty" }]),
    }));
    const bundle = accountExportBundle("claude.zip", zip);
    expect(bundle.person).toContain("Runs a bakery.");
    expect(bundle.secretsLeftOut).toBe(1);
    expect(bundle.bots).toEqual([{ name: "Launch", role: "Spring launch", personality: "Plan the launch.", connectors: [], memory: { main: "Launch is in May.", topics: [] } }]);
    expect(JSON.stringify(bundle)).not.toContain("PRIVATE CHAT TEXT");
    expect(JSON.stringify(bundle)).not.toContain("me@example.com");
  });

  it("says a ChatGPT export holds no saved memories, and takes a memory file if one is there", () => {
    const plain = accountExportBundle("chatgpt.zip", readZip(makeZip({ "conversations.json": "[]", "chat.html": "<html/>" })));
    expect(plain.notes).toEqual([{ key: "setup.note.noMemories" }]);
    expect(plain.person).toBeUndefined();
    const withMemory = accountExportBundle("chatgpt.zip", readZip(makeZip({ "conversations-001.json": "[]", "memories.json": JSON.stringify([{ content: "Likes short answers." }, "Lives in Lyon."]) })));
    expect(withMemory.person).toBe("- Likes short answers.\n- Lives in Lyon.");
  });

  it("refuses an archive that is neither", () => {
    expect(() => accountExportBundle("photos.zip", readZip(makeZip({ "a.jpg": "x" })))).toThrow(/not an account export/);
  });
});
