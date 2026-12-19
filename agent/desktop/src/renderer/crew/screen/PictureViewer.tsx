import { useEffect, useState } from "react";
import { MediaViewer, type MediaItem } from "../../ui/index.js";
import { clock } from "./state.js";

/** A step's caption in plain words: an address reads as its site and path, without scheme or port. */
export function plainCaption(caption: string): string {
  return caption.replace(/\bhttps?:\/\/([^\s/:]+)(?::\d+)?(\/[^\s]*)?/g, (_, host: string, path?: string) => `${host}${path && path !== "/" ? path.replace(/\/$/, "") : ""}`);
}

/** An empty picture shown until a step's picture has loaded. */
const BLANK = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";

/**
 * Every picture of a chat in the shared media viewer, starting at `start`: arrows step, the filmstrip
 * picks, Escape closes. Pictures load once each through `load`.
 */
export function PictureViewer({ records, start, load, onClose }: {
  records: readonly { id: string; caption: string; at: number }[]; start: string; load(id: string): Promise<string>; onClose(): void;
}) {
  const [index, setIndex] = useState(() => Math.max(0, records.findIndex((record) => record.id === start)));
  const [urls, setUrls] = useState<Record<string, string>>({});
  const ids = records.map((record) => record.id).join(" ");
  useEffect(() => {
    let live = true;
    for (const record of records) void load(record.id).then((url) => { if (live) setUrls((current) => ({ ...current, [record.id]: url })); }, () => {});
    return () => { live = false; };
  }, [ids]);
  // The list arrives after the viewer opens: keep showing the picture that was asked for.
  useEffect(() => { const at = records.findIndex((record) => record.id === start); if (at >= 0) setIndex(at); }, [ids.length > 0]);
  const items: MediaItem[] = records.map((record) => ({ kind: "image", src: urls[record.id] ?? BLANK, thumb: urls[record.id] ?? BLANK, title: plainCaption(record.caption), meta: clock(record.at) }));
  if (!items.length) return null;
  return <MediaViewer items={items} index={Math.min(index, items.length - 1)} onIndex={setIndex} onClose={onClose} filmstrip={items.length > 1} />;
}
