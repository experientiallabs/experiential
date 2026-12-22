import { expect, it } from "vitest";
import type { CrewBot } from "../shared.js";
import { botInstructions, FULL_ACCESS_RULE } from "./crew-prompts.js";

const bot = (level: "ask" | "full") => ({ name: "Nova", role: "", personality: "", settings: { approval: { level, allowlist: [] }, replyStyle: "default" } }) as unknown as CrewBot;

it("tells a Full access bot to wait for a yes before irreversible steps, and no other bot", () => {
  expect(botInstructions(bot("full"))).toContain(FULL_ACCESS_RULE);
  expect(FULL_ACCESS_RULE).toMatch(/book, buy, pay, send, sign up for anything or cancel/);
  expect(botInstructions(bot("ask"))).not.toContain(FULL_ACCESS_RULE);
});
