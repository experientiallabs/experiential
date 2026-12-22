import { describe, expect, it } from "vitest";
import type { CrewBot, CrewChannel } from "../../../shared.js";
import type { DiscoveryView } from "../../../main/crew-features/discovery.js";
import { newItemShows, workspaceEntryShows, workspaceRowShows } from "./gates.js";
import { nextStep } from "./HomeNext.js";
import { exposed } from "./store.js";

const at = "2026-12-22T00:00:00.000Z";
const state = (change: Partial<DiscoveryView> = {}): DiscoveryView => ({ version: 1, showAll: false, unlocked: {}, nudges: {}, dismissedNext: [], hintsOff: false, ...change });
const bot = (name: string) => ({ id: name, name, archivedAt: null }) as unknown as CrewBot;
const words = {
  secondBot: () => ({ title: "second", action: "a", run: () => {} }), channel: (a: string, b: string) => ({ title: `channel ${a} ${b}`, action: "a", run: () => {} }),
  automation: (name: string) => ({ title: `automation ${name}`, action: "a", run: () => {} }), connector: (name: string) => ({ title: `connector ${name}`, action: "a", run: () => {} }),
};
const roster = (bots: CrewBot[], channels = 0) => ({ roster: { version: 3, bots, channels: Array.from({ length: channels }, () => ({}) as CrewChannel) } as never });

describe("what shows", () => {
  it("hides nothing until the host answered, and everything under Show all features", () => {
    expect(exposed(null, "board")).toBe(false);
    expect(exposed(state(), "board")).toBe(false);
    expect(exposed(state({ unlocked: { board: at } }), "board")).toBe(true);
    expect(exposed(state({ showAll: true }), "board")).toBe(true);
  });
  it("shows a Workspace page once reached or once something is in it; pages without a gate always", () => {
    expect(workspaceEntryShows(state(), "board")).toBe(false);
    expect(workspaceEntryShows(state(), "board", true)).toBe(true);
    expect(workspaceEntryShows(state({ unlocked: { board: at } }), "board")).toBe(true);
    expect(workspaceEntryShows(state(), "templates")).toBe(true);
    expect(workspaceRowShows(state())).toBe(false);
    expect(workspaceRowShows(state({ unlocked: { files: at } }))).toBe(true);
    expect(workspaceRowShows(state({ unlocked: { channels: at } }))).toBe(false);
  });
  it("offers New department and New automation in the + menu only once they can mean something", () => {
    expect(newItemShows(state(), "department")).toBe(false);
    expect(newItemShows(state({ unlocked: { departments: at } }), "department")).toBe(true);
    expect(newItemShows(state(), "automation")).toBe(false);
    expect(newItemShows(state({ unlocked: { "first-reply": at } }), "automation")).toBe(true);
    expect(newItemShows(state(), "import")).toBe(true);
  });
});

describe("Home's next step", () => {
  it("suggests one step at a time, in order, and nothing once everything shows", () => {
    expect(nextStep(state(), roster([]), words)).toBeNull();
    expect(nextStep(state(), roster([bot("Ava")]), words)?.id).toBe("second-bot");
    expect(nextStep(state({ dismissedNext: ["second-bot"] }), roster([bot("Ava")]), words)).toBeNull();
    expect(nextStep(state(), roster([bot("Ava"), bot("Sam")]), words)?.title).toBe("channel Ava Sam");
    expect(nextStep(state({ unlocked: { "first-reply": at } }), roster([bot("Ava"), bot("Sam")], 1), words)?.title).toBe("automation Ava");
    expect(nextStep(state({ unlocked: { "first-reply": at, automations: at } }), roster([bot("Ava"), bot("Sam")], 1), words)?.id).toBe("connector");
    expect(nextStep(state({ unlocked: { "first-reply": at, automations: at, connectors: at } }), roster([bot("Ava"), bot("Sam")], 1), words)).toBeNull();
    expect(nextStep(state({ showAll: true }), roster([bot("Ava")]), words)).toBeNull();
    expect(nextStep(state({ hintsOff: true }), roster([bot("Ava")]), words)).toBeNull();
  });
});

describe("Make it an automation", () => {
  const turn = (prompt: string, tools: string[] = []) => ({ id: "t", index: 0, events: [
    { seq: 1, ts: 1, type: "run_start", runId: "r", model: "m", prompt, attachments: [], restored: false },
    ...tools.map((name, index) => ({ seq: index + 2, ts: 2, type: "tool_end", id: String(index), name, isError: false, output: "", durationMs: 1 })),
  ] }) as never;
  it("follows a message that asks for something repeating, until the bot set it up itself", async () => {
    const { asksToRepeat } = await import("./automate.js");
    expect(asksToRepeat(turn("Send me the news every morning"))).toBe(true);
    expect(asksToRepeat(turn("remind me to call Sam"))).toBe(true);
    expect(asksToRepeat(turn("a weekly summary please"))).toBe(true);
    expect(asksToRepeat(turn("What is everything about?"))).toBe(false);
    expect(asksToRepeat(turn("Send me the news every morning", ["trigger"]))).toBe(false);
  });
  it("understands a repeating request in every language Crew ships, whatever the window's language", async () => {
    const { asksToRepeat } = await import("./automate.js");
    for (const text of ["Schick mir jeden Morgen die Nachrichten", "Envíame las noticias cada mañana", "هر روز اخبار را بفرست", "Envoie-moi les nouvelles chaque matin",
      "मुझे हर सुबह खबरें भेजो", "Kirim berita setiap pagi", "Mandami le notizie ogni mattina", "毎朝ニュースを送って", "매일 아침 뉴스를 보내줘", "Wysyłaj mi wiadomości codziennie", "Stuur me elke ochtend het nieuws",
      "Me mande as notícias todo dia", "Присылай новости каждое утро", "ส่งข่าวให้ฉันทุกเช้า", "Bana her sabah haberleri gönder", "Надсилай новини щоранку", "Gửi tin tức cho tôi mỗi sáng",
      "每天早上给我发新闻", "每天早上給我發新聞", "Send me the news every morning"]) expect(asksToRepeat(turn(text)), text).toBe(true);
    for (const text of ["Was ist das?", "Qu'est-ce que c'est ?", "これは何ですか", "Сделай отчёт", "dailymotion link please", "Everyday items list"]) expect(asksToRepeat(turn(text)), text).toBe(false);
  });
});

describe("lines under a reply", () => {
  it("names a connector of the directory the talk mentions, by its product name", async () => {
    const { namedConnector } = await import("./lines.js");
    expect(namedConnector("Can you read my Slack channels?", "")).toBe("Slack");
    expect(namedConnector("", "Ich kann GitHub-Issues lesen, wenn du es verbindest.")).toBe("GitHub");
    expect(namedConnector("slacker news", "")).toBeNull();
    expect(namedConnector("nothing here", "")).toBeNull();
  });
});
