/**
 * Framing math for an uploaded avatar picture. The picture covers a square preview of `view` pixels
 * (shown as a circle); `zoom` (1 to 3) scales it further and `pan` moves it from the centered position,
 * in preview pixels. Pan is always clamped so the picture covers the whole square.
 */
export const MIN_ZOOM = 1;
export const MAX_ZOOM = 3;

export interface Size { width: number; height: number }
export interface Pan { x: number; y: number }
export interface CropRect { x: number; y: number; size: number }

export function clampZoom(zoom: number): number {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, Number.isFinite(zoom) ? zoom : MIN_ZOOM));
}

/** Preview pixels per source pixel. */
export function framingScale(image: Size, view: number, zoom: number): number {
  return (view / Math.min(image.width, image.height)) * clampZoom(zoom);
}

/** The pan nearest to `pan` that keeps the picture covering the preview. */
export function clampPan(image: Size, view: number, zoom: number, pan: Pan): Pan {
  const scale = framingScale(image, view, zoom);
  const limitX = Math.max(0, (image.width * scale - view) / 2);
  const limitY = Math.max(0, (image.height * scale - view) / 2);
  const clamp = (value: number, limit: number) => Math.min(limit, Math.max(-limit, value)) || 0;
  return { x: clamp(pan.x, limitX), y: clamp(pan.y, limitY) };
}

/** The square of the source picture the preview shows, in source pixels. */
export function cropRect(image: Size, view: number, zoom: number, pan: Pan): CropRect {
  const scale = framingScale(image, view, zoom);
  const { x, y } = clampPan(image, view, zoom, pan);
  const size = view / scale;
  return { x: image.width / 2 - x / scale - size / 2, y: image.height / 2 - y / scale - size / 2, size };
}

/** Where the picture sits in the preview: its top-left corner and drawn size, in preview pixels. */
export function placement(image: Size, view: number, zoom: number, pan: Pan): { left: number; top: number; width: number; height: number } {
  const scale = framingScale(image, view, zoom);
  const { x, y } = clampPan(image, view, zoom, pan);
  const width = image.width * scale, height = image.height * scale;
  return { left: (view - width) / 2 + x, top: (view - height) / 2 + y, width, height };
}
