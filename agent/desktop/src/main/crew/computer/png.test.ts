import { inflateSync } from "node:zlib";
import { expect, it } from "vitest";
import { encodePng, pngSize } from "./png.js";

it("encodes RGB pixels as a PNG that reads back", () => {
  const pixels = new Uint8Array([255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 9, 9]);
  const png = encodePng(2, 2, pixels);
  expect(pngSize(png)).toEqual({ width: 2, height: 2 });
  const idat = png.indexOf("IDAT");
  const length = png.readUInt32BE(idat - 4);
  const raw = inflateSync(png.subarray(idat + 4, idat + 4 + length));
  expect([...raw]).toEqual([0, 255, 0, 0, 0, 255, 0, 0, 0, 0, 255, 9, 9, 9]);
  expect(() => encodePng(3, 2, pixels)).toThrow(/does not match/);
  expect(pngSize(Buffer.from("not a png at all, really"))).toBeNull();
});
