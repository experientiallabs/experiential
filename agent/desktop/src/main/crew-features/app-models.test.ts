import { describe, expect, it } from "vitest";
import { appBackupModel, appHelperModel, appModels } from "./app-models.js";
import { helperModel } from "./gateway-chat.js";
import type { CrewFeatureContext } from "./types.js";

const listing = (ids: string[]) => (async () => new Response(JSON.stringify({ data: ids.map((id) => ({ id })) }), { status: 200 })) as unknown as typeof fetch;
const gateway = { baseUrl: "http://127.0.0.1:9/v1", apiKey: "xpl_test" };

describe("app models", () => {
  it("keeps the helper and backup models, and background work prefers the helper", async () => {
    const files = new Map<string, unknown>();
    const ctx = { readJson: async (file: string, fallback: unknown) => files.get(file) ?? fallback, writeJson: async (file: string, value: unknown) => { files.set(file, value); } } as unknown as CrewFeatureContext;
    await appModels.onReady!(ctx);
    expect(await helperModel(gateway, undefined, "experiential-large", { fetch: listing(["experiential-large", "experiential-small"]) })).toBe("experiential-small");
    const set = appModels.handlers!.set!;
    await set(ctx, { helper: "experiential-large", backup: "experiential-small" });
    expect([appHelperModel(), appBackupModel()]).toEqual(["experiential-large", "experiential-small"]);
    expect(await helperModel(gateway, undefined, undefined, { fetch: listing(["experiential-large", "experiential-small"]) })).toBe("experiential-large");
    expect(files.get("app-models.json")).toEqual({ helper: "experiential-large", backup: "experiential-small" });
    await expect(set(ctx, { helper: "bad model" })).rejects.toThrow("Choose one of your models.");
    await set(ctx, { helper: null });
    expect(appHelperModel()).toBeNull();
  });
});
