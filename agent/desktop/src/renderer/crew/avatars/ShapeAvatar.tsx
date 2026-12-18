import { useId, type CSSProperties } from "react";
import type { CrewColor } from "../../../crew-types.js";
import { EYE_R, faceDrawings, STROKE, type FaceEye, type FaceMark } from "./faces.js";
import { faceInk } from "./ink.js";
import { shapeDrawings, VIEW, type ShapeAvatarValue } from "./shapes.js";

/** How a shape's face moves: working blinks and glances, queued looks up, sleeping closes its lids. */
export type ShapeMotion = "working" | "queued" | "sleeping";

function Mark({ mark, width }: { mark: FaceMark; width: number }) {
  return mark.kind === "fill" ? <path d={mark.d} className="crew-shape-ink" />
    : <path d={mark.d} className="crew-shape-line" strokeWidth={width} />;
}

function Eye({ eye, width }: { eye: FaceEye; width: number }) {
  switch (eye.kind) {
    case "open": return <circle className="crew-shape-ink crew-shape-eye" cx={eye.cx} cy={eye.cy} r={EYE_R} />;
    case "fill": return <path d={eye.d} className="crew-shape-ink" />;
    case "stroke": return <path d={eye.d} className="crew-shape-line" strokeWidth={width} />;
  }
}

/**
 * A shape avatar's drawing. Render it inside a `.crew-avatar[data-color]` element (BotAvatar does),
 * which provides the bot's color as `--avatar`.
 */
export function ShapeAvatar({ avatar, color, motion }: { avatar: ShapeAvatarValue; color: CrewColor; motion?: ShapeMotion }) {
  const clip = `crew-shape-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const shape = shapeDrawings[avatar.shape] ?? shapeDrawings.round;
  const face = faceDrawings[avatar.face] ?? faceDrawings.calm;
  const eyes = motion === "sleeping" ? faceDrawings.sleepy.eyes : face.eyes;
  const brow = motion === "sleeping" ? undefined : face.brow;
  // Every face stroke is the same width on screen, whatever the shape scales the face by.
  const width = STROKE / shape.face.scale;
  return <svg className="crew-shape" viewBox={`0 0 ${VIEW} ${VIEW}`} data-finish={avatar.finish} data-motion={motion}
    style={{ "--avatar-face": faceInk(color, avatar.ink, avatar.finish) } as CSSProperties} aria-hidden="true" focusable="false">
    {avatar.finish === "soft" && <>
      <defs><clipPath id={clip}><path d={shape.d} /></clipPath></defs>
      <path d={shape.d} className="crew-shape-tint" />
      {/* The clip sits on an untransformed group: on the moved path it would move with it. */}
      <g clipPath={`url(#${clip})`}><path d={shape.d} className="crew-shape-fill" transform="translate(4 4)" /></g>
    </>}
    {avatar.finish === "flat" && <path d={shape.d} className="crew-shape-fill" />}
    {avatar.finish === "line" && <>
      {/* A 4px stroke under a surface fill leaves exactly its outer 2px, one clean outline even where subpaths overlap. */}
      <path d={shape.d} className="crew-shape-outline" strokeWidth={4} vectorEffect="non-scaling-stroke" />
      <path d={shape.d} className="crew-shape-surface" />
    </>}
    <g transform={`translate(${shape.face.x} ${shape.face.y}) scale(${shape.face.scale})`}>
      <g className="crew-shape-eyes">
        <Eye eye={eyes[0]} width={width} />
        <Eye eye={eyes[1]} width={width} />
        {brow && <Mark mark={brow} width={width} />}
      </g>
      <Mark mark={face.mouth} width={width} />
    </g>
  </svg>;
}
