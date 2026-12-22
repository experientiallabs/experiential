import { useEffect, useState } from "react";
import { ROOMS_FEATURE } from "../../../../crew-rooms.js";
import { roomsApi } from "./store.js";

/**
 * Channel conversations whose message waits to be answered (a member busy elsewhere, or messages
 * queued behind the round), read again whenever a channel changes. The sidebar shows them "Queued".
 */
export function useWaitingTurns(): ReadonlySet<string> {
  const [waiting, setWaiting] = useState<ReadonlySet<string>>(() => new Set());
  useEffect(() => {
    let live = true;
    const read = () => void roomsApi.waiting().then((ids) => { if (live) setWaiting(new Set(ids)); }, () => {});
    read();
    const off = window.desktop.onEvent((event) => { if (event.type === "crew-feature" && event.feature === ROOMS_FEATURE && event.name === "changed") read(); });
    return () => { live = false; off(); };
  }, []);
  return waiting;
}
