import { describe, expect, it } from "vitest";
import { clampPan, clampZoom, cropRect, placement } from "./framing.js";

const wide = { width: 400, height: 200 };

describe("avatar framing", () => {
  it("shows the centered square of the short side at zoom 1", () => {
    expect(cropRect(wide, 100, 1, { x: 0, y: 0 })).toEqual({ x: 100, y: 0, size: 200 });
  });

  it("zooming shrinks the crop around the center", () => {
    expect(cropRect(wide, 100, 2, { x: 0, y: 0 })).toEqual({ x: 150, y: 50, size: 100 });
  });

  it("panning right shows more of the left side", () => {
    // Scale is 0.5 preview px per source px, so 20 preview px is 40 source px.
    expect(cropRect(wide, 100, 1, { x: 20, y: 0 })).toEqual({ x: 60, y: 0, size: 200 });
  });

  it("clamps the pan so the picture always covers the preview", () => {
    expect(clampPan(wide, 100, 1, { x: 999, y: 30 })).toEqual({ x: 50, y: 0 });
    expect(clampPan(wide, 100, 1, { x: -999, y: -30 })).toEqual({ x: -50, y: 0 });
    const crop = cropRect(wide, 100, 1, { x: 999, y: 0 });
    expect(crop.x).toBe(0);
    expect(crop.x + crop.size).toBeLessThanOrEqual(wide.width);
  });

  it("keeps every crop inside the picture", () => {
    for (const zoom of [1, 1.5, 2.25, 3]) for (const x of [-500, -10, 0, 40, 500]) for (const y of [-500, 0, 500]) {
      const crop = cropRect(wide, 168, zoom, { x, y });
      expect(crop.x).toBeGreaterThanOrEqual(-1e-9);
      expect(crop.y).toBeGreaterThanOrEqual(-1e-9);
      expect(crop.x + crop.size).toBeLessThanOrEqual(wide.width + 1e-9);
      expect(crop.y + crop.size).toBeLessThanOrEqual(wide.height + 1e-9);
    }
  });

  it("clamps zoom to 1..3", () => {
    expect(clampZoom(0.2)).toBe(1);
    expect(clampZoom(7)).toBe(3);
    expect(clampZoom(Number.NaN)).toBe(1);
  });

  it("places the picture to match the crop", () => {
    expect(placement(wide, 100, 1, { x: 20, y: 0 })).toEqual({ left: -30, top: 0, width: 200, height: 100 });
  });
});
