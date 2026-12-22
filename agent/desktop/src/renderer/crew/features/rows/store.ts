import { useEffect, useState } from "react";
import { ROWS_FEATURE, type RowLine, type RowsApi } from "../../../../crew-rows.js";
import { crewFeature } from "../../view.js";

export const rowsApi = crewFeature<RowsApi>(ROWS_FEATURE);

/** Every conversation's last line and unread reply (host: `main/crew-features/rows.ts`), read again on each change. */
export function useRowLines(): Readonly<Record<string, RowLine>> {
  const [lines, setLines] = useState<Readonly<Record<string, RowLine>>>({});
  useEffect(() => {
    let live = true;
    const read = () => void rowsApi.lines().then((next) => { if (live) setLines(next); }, () => {});
    read();
    const off = window.desktop.onEvent((event) => { if (event.type === "crew-feature" && event.feature === ROWS_FEATURE && event.name === "changed") read(); });
    return () => { live = false; off(); };
  }, []);
  return lines;
}

/** The newest line among conversations (a bot's main conversation and threads). */
export function newestLine(lines: Readonly<Record<string, RowLine>>, ids: readonly string[]): RowLine | null {
  return ids.flatMap((id) => lines[id] ? [lines[id]!] : []).sort((a, b) => b.at - a.at)[0] ?? null;
}
