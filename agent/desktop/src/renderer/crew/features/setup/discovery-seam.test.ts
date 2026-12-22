import { afterEach, describe, expect, it, vi } from "vitest";
import { kindsOf, unlockDiscovered } from "./discovery-seam.js";

afterEach(() => vi.unstubAllGlobals());
function host(answer: (feature: string, name: string, kinds: unknown) => Promise<unknown>) {
  const calls: unknown[][] = [];
  vi.stubGlobal("window", { desktop: { crew: { invoke: (feature: string, name: string, kinds: unknown) => { calls.push([feature, name, kinds]); return answer(feature, name, kinds); } } } });
  return calls;
}

describe("the setup and import seam to discovery", () => {
  it("passes what was created, once per kind, to the discovery feature", async () => {
    const calls = host(async () => ({}));
    await unlockDiscovered(["bots"]);
    await unlockDiscovered(["bots", "channels", "channels"]);
    await unlockDiscovered([]);
    expect(calls).toEqual([["discovery", "unlock", ["bots"]], ["discovery", "unlock", ["bots", "channels"]]]);
  });
  it("fails loudly when the feature refuses", async () => {
    host(async () => { throw new Error("Unknown feature."); });
    await expect(unlockDiscovered(["skills"])).rejects.toThrow("Unknown feature.");
  });
  it("names the kinds an import added or replaced", () => {
    expect(kindsOf({ added: [{ group: "skills" }, { group: "bots" }], replaced: [{ group: "automations" }], skipped: [] } as never)).toEqual(["skills", "bots", "automations"]);
  });
});
