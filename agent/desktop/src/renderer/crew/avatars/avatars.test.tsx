import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { crewColors, crewFaces, crewFinishes, crewInks, crewShapes } from "../../../crew-types.js";
import { BotAvatar } from "../Avatar.js";
import { faceDrawings } from "./faces.js";
import { avatarColors, contrast, DARK_INK, faceInk, inkOn, LIGHT_INK } from "./ink.js";
import { ShapeAvatar } from "./ShapeAvatar.js";
import { isShapeAvatar, shapeDrawings } from "./shapes.js";

const PATH = /^[MmLlHhVvCcSsQqTtAaZz0-9 .,-]+$/;

/** Every tag closes in order and every `d` is plain path data: what a browser needs to draw it. */
function wellFormed(svg: string) {
  const stack: string[] = [];
  for (const [, closing, name, body] of svg.matchAll(/<(\/?)([a-zA-Z]+)([^>]*)>/g)) {
    if (closing) expect(stack.pop()).toBe(name);
    else if (!body!.endsWith("/")) stack.push(name!);
  }
  expect(stack).toEqual([]);
  for (const [, d] of svg.matchAll(/ d="([^"]*)"/g)) expect(d).toMatch(PATH);
  expect(svg).not.toMatch(/NaN|undefined|Infinity/);
}

describe("avatar colors", () => {
  it("mirrors the avatar palette tokens in style.css exactly, all twelve colors, and crew.css uses them", () => {
    const tokens = readFileSync(fileURLToPath(new URL("../../style.css", import.meta.url)), "utf8");
    const css = readFileSync(fileURLToPath(new URL("../crew.css", import.meta.url)), "utf8");
    for (const color of crewColors) {
      const { light, dark } = avatarColors[color];
      expect(dark).toBe(light);
      expect(tokens).toContain(`--avatar-${color}: ${light};`);
      expect(css).toContain(color === "green" ? "--avatar: var(--avatar-green);" : `[data-color="${color}"] { --avatar: var(--avatar-${color}); }`);
    }
  });

  it("auto ink is light on every arm (one saturated palette in both themes), with readable contrast", () => {
    for (const color of crewColors) {
      const { light, dark } = avatarColors[color];
      expect(inkOn(light), color).toBe("light");
      expect(inkOn(dark), color).toBe("light");
      expect(contrast(light, LIGHT_INK), color).toBeGreaterThanOrEqual(4.4);
      expect(contrast(dark, LIGHT_INK), color).toBeGreaterThanOrEqual(4.5);
      expect(faceInk(color, "auto", "flat")).toBe(`light-dark(${LIGHT_INK}, ${LIGHT_INK})`);
    }
  });

  it("picks ink by luminance: light on dark fills, dark on light ones", () => {
    expect(inkOn("#000000")).toBe("light");
    expect(inkOn("#ffffff")).toBe("dark");
    expect(inkOn("#777777")).toBe("light");
    expect(inkOn("#a0a0a0")).toBe("dark");
  });

  it("forced ink wins, and an outlined face takes the bot's color", () => {
    expect(faceInk("lime", "dark", "flat")).toBe(DARK_INK);
    expect(faceInk("lime", "light", "soft")).toBe(LIGHT_INK);
    expect(faceInk("lime", "auto", "line")).toBe("var(--avatar)");
  });
});

describe("shape avatars", () => {
  it("draws every shape with every face and finish as a well-formed SVG", () => {
    for (const shape of crewShapes) for (const face of crewFaces) for (const finish of crewFinishes) {
      const svg = renderToStaticMarkup(<ShapeAvatar avatar={{ kind: "shape", shape, face, ink: "auto", finish }} color="teal" />);
      expect(svg.startsWith("<svg")).toBe(true);
      expect(svg).toContain(shapeDrawings[shape].d);
      wellFormed(svg);
    }
  });

  it("gives every face two eyes and a mouth, and only curious a brow", () => {
    for (const face of crewFaces) {
      expect(faceDrawings[face].eyes).toHaveLength(2);
      expect(Boolean(faceDrawings[face].brow)).toBe(face === "curious");
    }
    expect(faceDrawings.wink.eyes.map((eye) => eye.kind)).toEqual(["open", "stroke"]);
  });

  it("soft clips its second tone to its own instance", () => {
    const svg = renderToStaticMarkup(<>{[0, 1].map((key) => <ShapeAvatar key={key} avatar={{ kind: "shape", shape: "cloud", face: "calm", ink: "auto", finish: "soft" }} color="blue" />)}</>);
    const ids = [...svg.matchAll(/clipPath id="([^"]+)"/g)].map((match) => match[1]);
    expect(new Set(ids).size).toBe(2);
    for (const id of ids) expect(svg).toContain(`url(#${id})`);
  });

  it("moves for its status and closes its lids when paused", () => {
    const avatar = { kind: "shape", shape: "round", face: "happy", ink: "auto", finish: "flat" } as const;
    const html = (state?: "working" | "queued" | "approval", paused = false) =>
      renderToStaticMarkup(<BotAvatar bot={{ name: "Ada", color: "green", avatar, paused }} size={36} state={state} />);
    expect(html("working")).toContain('data-motion="working"');
    expect(html("queued")).toContain('data-motion="queued"');
    expect(html("approval", true)).not.toContain("data-motion");
    const sleeping = html(undefined, true);
    expect(sleeping).toContain('data-motion="sleeping"');
    expect(sleeping).not.toContain("<circle");
    expect(html("working")).toContain("crew-avatar-status");
  });

  it("keeps initial and picture avatars as they were", () => {
    expect(renderToStaticMarkup(<BotAvatar bot={{ name: "ada", color: "pink" }} />)).toContain(">A<");
    expect(renderToStaticMarkup(<BotAvatar bot={{ name: "a", color: "pink", avatar: { kind: "image", dataUrl: "data:image/png;base64,AA==" } }} />)).toContain("<img");
  });
});

describe("isShapeAvatar", () => {
  const good = { kind: "shape", shape: "hex", face: "wink", ink: "dark", finish: "line" };
  it("accepts every combination", () => {
    for (const shape of crewShapes) for (const face of crewFaces) for (const ink of crewInks) for (const finish of crewFinishes) {
      expect(isShapeAvatar({ kind: "shape", shape, face, ink, finish })).toBe(true);
    }
  });
  it("refuses anything else", () => {
    for (const bad of [null, undefined, "shape", [], { kind: "initial" }, { ...good, shape: "heart" }, { ...good, face: "angry" },
      { ...good, ink: "red" }, { ...good, finish: "glow" }, { ...good, extra: 1 }, { ...good, kind: "image" }]) {
      expect(isShapeAvatar(bad)).toBe(false);
    }
    const { finish: _finish, ...missing } = good;
    expect(isShapeAvatar(missing)).toBe(false);
  });
});
