import { crewFaces, crewFinishes, crewInks, crewShapes, type CrewAvatar, type CrewShape } from "../../../crew-types.js";

/**
 * Silhouettes for shape avatars on a 64x64 view box. Pure data (no DOM) so the host can validate
 * avatars with `isShapeAvatar`. Every path winds clockwise, so a shape made of several overlapping
 * subpaths fills as their union under the nonzero rule. Sizes are optical, not geometric: a square
 * or a star is drawn larger or smaller than the circle until they look the same weight.
 */
export const VIEW = 64;

export interface ShapeDrawing {
  /** The silhouette, one or more clockwise subpaths. */
  d: string;
  /** Where the face sits and how large it is (1 = the round face). */
  face: { x: number; y: number; scale: number };
}

type Point = [number, number];
const n = (value: number) => Number(value.toFixed(2));

function circle(cx: number, cy: number, r: number): string {
  return `M${n(cx - r)} ${n(cy)}A${r} ${r} 0 1 1 ${n(cx + r)} ${n(cy)}A${r} ${r} 0 1 1 ${n(cx - r)} ${n(cy)}Z`;
}

function roundedRect(x: number, y: number, width: number, height: number, r: number): string {
  const right = x + width, bottom = y + height;
  return `M${x + r} ${y}H${right - r}A${r} ${r} 0 0 1 ${right} ${y + r}V${bottom - r}A${r} ${r} 0 0 1 ${right - r} ${bottom}`
    + `H${x + r}A${r} ${r} 0 0 1 ${x} ${bottom - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}

/** A polygon whose corners are rounded-control with quadratic curves of about `r` units. */
function roundedPolygon(points: Point[], r: number): string {
  const toward = (from: Point, to: Point, distance: number): Point => {
    const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
    const step = Math.min(distance, length / 2) / length;
    return [from[0] + (to[0] - from[0]) * step, from[1] + (to[1] - from[1]) * step];
  };
  return points.map((point, index) => {
    const before = toward(point, points[(index + points.length - 1) % points.length]!, r);
    const after = toward(point, points[(index + 1) % points.length]!, r);
    return `${index ? "L" : "M"}${n(before[0])} ${n(before[1])}Q${n(point[0])} ${n(point[1])} ${n(after[0])} ${n(after[1])}`;
  }).join("") + "Z";
}

/** Points around a center, starting straight up, going clockwise. */
function radial(cx: number, cy: number, radii: number[], count: number): Point[] {
  return Array.from({ length: count }, (_, index) => {
    const angle = -Math.PI / 2 + (index * 2 * Math.PI) / count;
    const radius = radii[index % radii.length]!;
    return [cx + Math.cos(angle) * radius, cy + Math.sin(angle) * radius];
  });
}

export const shapeDrawings: Record<CrewShape, ShapeDrawing> = {
  round: { d: circle(32, 32, 27), face: { x: 32, y: 32, scale: 1 } },
  square: { d: roundedRect(7, 7, 50, 50, 14), face: { x: 32, y: 32, scale: 1 } },
  drop: {
    d: "M32 4C41 14 55 26 55 39A23 23 0 0 1 9 39C9 26 23 14 32 4Z",
    face: { x: 32, y: 40, scale: 1 },
  },
  hex: { d: roundedPolygon(radial(32, 32, [29], 6), 6), face: { x: 32, y: 32, scale: 1 } },
  star: { d: roundedPolygon(radial(32, 34, [31, 15.5], 10), 3.5), face: { x: 32, y: 35, scale: 0.82 } },
  cloud: {
    d: roundedRect(4, 30, 56, 23, 11.5) + circle(22, 30, 12.5) + circle(40, 25, 15),
    face: { x: 32, y: 37, scale: 1 },
  },
  leaf: { d: "M8 56C8 25 25 8 56 8C56 39 39 56 8 56Z", face: { x: 32, y: 32, scale: 0.92 } },
  spark: {
    d: "M32 2Q37 27 62 32Q37 37 32 62Q27 37 2 32Q27 27 32 2Z",
    face: { x: 32, y: 32, scale: 0.78 },
  },
  stack: {
    d: roundedRect(15, 6, 34, 24, 10) + roundedRect(6, 23, 52, 35, 13),
    face: { x: 32, y: 41, scale: 1 },
  },
  orbit: { d: circle(29, 35, 23) + circle(53, 11, 7), face: { x: 29, y: 36, scale: 0.98 } },
};

export type ShapeAvatarValue = Extract<CrewAvatar, { kind: "shape" }>;
const SHAPE_KEYS = ["kind", "shape", "face", "ink", "finish"];

/** True for a well-formed shape avatar with exactly its five keys. Pure; the host validates with it. */
export function isShapeAvatar(value: unknown): value is ShapeAvatarValue {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const avatar = value as Record<string, unknown>;
  const keys = Object.keys(avatar);
  return avatar.kind === "shape" && keys.length === SHAPE_KEYS.length && keys.every((key) => SHAPE_KEYS.includes(key))
    && (crewShapes as readonly unknown[]).includes(avatar.shape) && (crewFaces as readonly unknown[]).includes(avatar.face)
    && (crewInks as readonly unknown[]).includes(avatar.ink) && (crewFinishes as readonly unknown[]).includes(avatar.finish);
}

/** The look a new shape avatar starts from. */
export const defaultShapeAvatar: ShapeAvatarValue = { kind: "shape", shape: "round", face: "calm", ink: "auto", finish: "flat" };
