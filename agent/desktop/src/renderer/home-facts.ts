import { useEffect, useState } from "react";
import type { HomeFacts } from "../home.js";

/**
 * The empty screen's local facts for a conversation or a new conversation in a project, read from
 * the main process (`desktop:home-facts`). Undefined until they arrive, null when they cannot be
 * read (the screen then shows its general words). Read again when `refresh` changes (a run ended, another account).
 */
export function useHomeFacts(target: { conversationId?: string | null; project?: string | null } | null, refresh?: unknown): HomeFacts | null | undefined {
  const [read, setRead] = useState<{ key: string; facts: HomeFacts | null } | null>(null);
  const place = target ? JSON.stringify([target.conversationId ?? null, target.project ?? null]) : null;
  const key = place === null ? null : JSON.stringify([place, refresh ?? null]);
  useEffect(() => {
    if (key === null || !target) return;
    let current = true;
    void window.desktop.homeFacts({ ...(target.conversationId ? { conversationId: target.conversationId } : {}), project: target.project ?? null })
      .then((facts) => { if (current) setRead({ key: place!, facts }); }, () => { if (current) setRead({ key: place!, facts: null }); });
    return () => { current = false; };
    // The key carries the target's values.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  // A refresh keeps showing the place's last facts until the new ones arrive.
  return read && read.key === place ? read.facts : undefined;
}
