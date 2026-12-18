import { expect, it } from "vitest";
import { cleanName, cleanSteps, requestKey, StepsStore, type SavedSteps } from "./steps.js";

it("keeps only successful, repeatable actions with small arguments", () => {
  expect(cleanSteps([
    { tool: "computer_screenshot", args: {} },
    { tool: "computer_click", args: { x: 1, y: 2, target: "Send" } },
    { tool: "computer_click", args: { x: 9, y: 9 }, failed: true },
    { tool: "bash", args: { command: "rm -rf ~" } },
    { tool: "computer_type", args: { text: "x".repeat(5000) } },
    { tool: "computer_key", args: { keys: "return" } },
  ])).toEqual([{ tool: "computer_click", args: { x: 1, y: 2, target: "Send" } }, { tool: "computer_key", args: { keys: "return" } }]);
  expect(() => cleanSteps([{ tool: "computer_screenshot", args: {} }])).toThrow(/no computer steps/);
  expect(() => cleanSteps("nope")).toThrow(/Choose the steps/);
  expect(cleanName("  Send   the  draft ")).toBe("Send the draft");
  expect(() => cleanName("")).toThrow(/Give the steps a name/);
});

it("saves, finds by id or name, renames, counts runs and removes routines", async () => {
  let saved: SavedSteps[] = [];
  const store = new StepsStore(async () => structuredClone(saved), async (list) => { saved = list; });
  const routine = await store.save("bot-1", "Send draft", [{ tool: "computer_click", args: { x: 1, y: 1 } }]);
  expect(await store.list("bot-2")).toEqual([]);
  expect((await store.find("bot-1", "send DRAFT")).id).toBe(routine.id);
  await expect(store.find("bot-1", "other")).rejects.toThrow(/Saved: Send draft/);
  await store.rename(routine.id, "Send it");
  await store.ran(routine.id);
  expect(saved[0]).toMatchObject({ name: "Send it", runs: 1 });
  await store.remove(routine.id);
  expect(saved).toEqual([]);
});

it("keys steps on the person's request: the same request finds them, saving it again replaces them", async () => {
  let saved: SavedSteps[] = [];
  const store = new StepsStore(async () => structuredClone(saved), async (list) => { saved = structuredClone(list); });
  expect(requestKey("  Send the weekly REPORT, please! ")).toBe("send the weekly report please");
  expect(requestKey("ok")).toBeUndefined();
  const first = await store.save("bot-1", "Report", [{ tool: "computer_click", args: { target: "Send" } }], "Send the weekly report, please!");
  expect(first.request).toBe("send the weekly report please");
  expect((await store.match("bot-1", "send the weekly report please"))?.id).toBe(first.id);
  expect(await store.match("bot-2", "send the weekly report please")).toBeUndefined();
  expect(await store.match("bot-1", "send the monthly report")).toBeUndefined();
  const second = await store.save("bot-1", "Report again", [{ tool: "computer_key", args: { keys: "return" } }], "send the weekly report please");
  expect(saved.map((entry) => entry.id)).toEqual([second.id]);
  await store.remove(second.id);
  expect(await store.match("bot-1", "send the weekly report please")).toBeUndefined();
});
