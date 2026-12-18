import { afterEach, beforeEach, expect, it } from "vitest";
import { startFakeGateway, type FakeGateway } from "../../../../src/testing/fake-gateway.js";
import { gatewayChat, helperModel, parseJsonAnswer } from "./gateway-chat.js";

let gateway: FakeGateway;
beforeEach(async () => { gateway = await startFakeGateway([], ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }))); });
afterEach(async () => { await gateway.close(); });

it("prefers the setting, then the fast helper model, then the bot's own", async () => {
  const key = { baseUrl: gateway.baseUrl, apiKey: "xpl_test" };
  expect(await helperModel(key, undefined, "experiential-large")).toBe("experiential-small");
  expect(await helperModel(key, "experiential-large", undefined)).toBe("experiential-large");
  gateway.setModels([{ id: "other", object: "model", created: 0, owned_by: "exp" }]);
  expect(await helperModel(key, "gone", "also-gone")).toBe("other");
});

it("streams one answer and reads JSON out of it", async () => {
  gateway.script([{ text: "Here:\n```json\n{\"facts\":[\"likes tea\"]}\n```" }]);
  const text = await gatewayChat({ baseUrl: gateway.baseUrl, apiKey: "xpl_test" }, { model: "experiential-small", messages: [{ role: "user", content: "hi" }], json: true });
  expect(parseJsonAnswer(text)).toEqual({ facts: ["likes tea"] });
  expect(gateway.completions().at(-1)).toMatchObject({ model: "experiential-small", stream: true, response_format: { type: "json_object" } });
  await expect(gatewayChat(null, { model: "m", messages: [] })).rejects.toThrow("Sign in");
});
