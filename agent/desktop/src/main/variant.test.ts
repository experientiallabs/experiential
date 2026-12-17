import { describe, expect, it } from "vitest";
import { desktopVariant, variantProfileName } from "./variant.js";

describe("desktop variant", () => {
  it("opens the classic app unless Crew is chosen", () => {
    expect(desktopVariant({})).toBe("classic");
    expect(desktopVariant({ EXP_CODE_DESKTOP_VARIANT: " Classic " })).toBe("classic");
    expect(desktopVariant({ EXP_CODE_DESKTOP_VARIANT: "crew" })).toBe("crew");
    expect(() => desktopVariant({ EXP_CODE_DESKTOP_VARIANT: "team" })).toThrow(/must be "classic" or "crew"/);
  });
  it("gives Crew its own profile", () => {
    expect(variantProfileName("classic")).toBeNull();
    expect(variantProfileName("crew")).toBe("EXP Code Crew");
  });
});
