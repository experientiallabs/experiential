import { describe, expect, it } from "vitest";
import { parseClipQuote, sizeLabel } from "./quote.js";

describe("clip quotes", () => {
  it("reads the tool's priced, over-budget and unpriced lines", () => {
    expect(parseClipQuote("About 20 credits for a 4 s 1280x720 clip on veo-3.")).toEqual({ kind: "priced", credits: 20, seconds: 4, size: "1280x720", model: "veo-3", overBudget: null });
    expect(parseClipQuote("About 2,000 credits for a 8 s 1920x1080 clip on veo-3.1-generate-preview. That is more than the 50 credits left in today's video budget.\nOther models for this: a."))
      .toEqual({ kind: "priced", credits: 2000, seconds: 8, size: "1920x1080", model: "veo-3.1-generate-preview", overBudget: 50 });
    expect(parseClipQuote("About 1 credit for a 4 s 720x1280 clip on m.")?.kind).toBe("priced");
    expect(parseClipQuote("The price of a 4 s 1920x1080 clip on veo-3 is not published, so it cannot be quoted.")).toEqual({ kind: "unpriced", seconds: 4, size: "1920x1080", model: "veo-3" });
    expect(parseClipQuote("About $0.20 for a 4 s 1280x720 clip on veo-3.")).toBeNull();
    expect(sizeLabel("1280x720")).toBe("1280×720");
  });
});
