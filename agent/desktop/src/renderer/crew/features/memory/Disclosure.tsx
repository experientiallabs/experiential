import { useCallback, useEffect, useState } from "react";
import type { Turn } from "../../../../shared.js";
import { useCrewFeatureEvent } from "../../view.js";
import { memoryApi } from "./api.js";
import { useT } from "../../locales/use-locale.js";

/** Run id to the bot whose private chat that run's recall used, or null; asked once per run. */
const known = new Map<string, string | null>();

/**
 * Under a channel reply whose bot recalled what it said in its private chat with the person: a quiet
 * line saying so, since the channel's other members see the reply.
 */
export function PrivateChatDisclosure({ turn, running }: { turn: Turn; running: boolean }) {
  const t = useT();
  const [name, setName] = useState<string | null>(known.get(turn.id) ?? null);
  const load = useCallback((force = false) => {
    if (!force && known.has(turn.id)) { setName(known.get(turn.id) ?? null); return; }
    void memoryApi.disclosures([turn.id]).then((rows) => { known.set(turn.id, rows[turn.id] ?? null); setName(rows[turn.id] ?? null); }, () => {});
  }, [turn.id]);
  // Asked again once the run ends: the record lands as the run starts, before the first reply arrives.
  useEffect(() => { load(!running); }, [load, running]);
  useCrewFeatureEvent("memory", "disclosures", () => load(true));
  if (!name) return null;
  return <p className="memory-disclosure" role="note">{t("mem2.memory.usedPrivate", { bot: name })}</p>;
}
