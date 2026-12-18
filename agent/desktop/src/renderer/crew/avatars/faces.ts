import type { CrewFace } from "../../../crew-types.js";

/**
 * Face drawings around (0, 0), sized for the round shape (eyes 16 units apart). One stroke weight
 * (STROKE) and one eye size for every face, so all faces share a hand. At a 16px avatar a unit is
 * a quarter pixel: eyes stay 2px dots and strokes 1px, the smallest size that still reads.
 */
export const STROKE = 4;
export const EYE_R = 4.4;
const EYE_X = 8;
const EYE_Y = -3;

/** An eye: an open dot (it blinks and glances), or a drawn path (a lid or a narrowed eye). */
export type FaceEye =
  | { kind: "open"; cx: number; cy: number }
  | { kind: "stroke"; d: string }
  | { kind: "fill"; d: string };
/** A mouth or brow: a stroked line, or a filled shape. */
export interface FaceMark { kind: "stroke" | "fill"; d: string }
export interface FaceDrawing { eyes: [FaceEye, FaceEye]; mouth: FaceMark; brow?: FaceMark }

const open = (x: number): FaceEye => ({ kind: "open", cx: x, cy: EYE_Y });
/** Closed lid curving down, as in sleep. */
const lid = (x: number): FaceEye => ({ kind: "stroke", d: `M${x - 4.5} ${EYE_Y + 0.5}Q${x} ${EYE_Y + 5} ${x + 4.5} ${EYE_Y + 0.5}` });
/** Closed eye curving up, as in a wink. */
const squint = (x: number): FaceEye => ({ kind: "stroke", d: `M${x - 4.5} ${EYE_Y + 1.5}Q${x} ${EYE_Y - 3.5} ${x + 4.5} ${EYE_Y + 1.5}` });
/** The lower half of an eye: a level gaze. */
const narrowed = (x: number): FaceEye => ({ kind: "fill", d: `M${x - 4.8} ${EYE_Y - 1}H${x + 4.8}A4.8 4.8 0 0 1 ${x - 4.8} ${EYE_Y - 1}Z` });

export const faceDrawings: Record<CrewFace, FaceDrawing> = {
  calm: { eyes: [open(-EYE_X), open(EYE_X)], mouth: { kind: "stroke", d: "M-5 7Q0 10.5 5 7" } },
  happy: { eyes: [open(-EYE_X), open(EYE_X)], mouth: { kind: "fill", d: "M-7 5.5H7Q7 13.5 0 13.5Q-7 13.5 -7 5.5Z" } },
  curious: {
    eyes: [open(-EYE_X), open(EYE_X)],
    brow: { kind: "stroke", d: "M3.5 -12.5L12 -14.5" },
    mouth: { kind: "stroke", d: "M-1 8.5a2.6 2.6 0 1 0 5.2 0a2.6 2.6 0 1 0 -5.2 0" },
  },
  focused: { eyes: [narrowed(-EYE_X), narrowed(EYE_X)], mouth: { kind: "stroke", d: "M-4.5 8H4.5" } },
  sleepy: { eyes: [lid(-EYE_X), lid(EYE_X)], mouth: { kind: "stroke", d: "M-2.5 8.5H2.5" } },
  wink: { eyes: [open(-EYE_X), squint(EYE_X)], mouth: { kind: "stroke", d: "M-5.5 6.5Q0 11.5 5.5 6.5" } },
};
