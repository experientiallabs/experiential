import { useEffect, useState } from "react";
import type { ComputerExtension, ComputerPlace, Pin } from "../../../main/crew/computer/api.js";
import type { CrewBot } from "../../../shared.js";
import { extensionOf, useCrewFeatureEvent } from "../view.js";
import { COMPUTER, computerApi } from "./state.js";

export const placeWords: Record<ComputerPlace, string> = { off: "No computer", auto: "Its pick", mac: "This Mac", sandbox: "Private sandbox" };

/** This chat's pin, kept fresh. */
export function usePin(conversationId: string): Pin | null {
  const [pin, setPin] = useState<Pin | null>(null);
  const load = () => void computerApi.pin(conversationId).then(setPin, () => setPin(null));
  useEffect(load, [conversationId]);
  useCrewFeatureEvent(COMPUTER, "pins", load);
  return pin;
}

/**
 * Under the message box: where this conversation works. Following the bot's Works on by default; the
 * user can pin this chat to a computer (or to none) without changing the bot.
 */
export function PlaceChip({ bot, report }: { bot: CrewBot; report: (problem: string) => void }) {
  const pin = usePin(bot.conversationId);
  const botPlace = extensionOf<ComputerExtension>(bot, COMPUTER)?.place ?? "off";
  if (botPlace === "off" && !pin) return null;
  const value = pin?.by === "user" ? pin.place : "follow";
  const follow = botPlace === "auto" && pin?.by === "bot" ? `${placeWords.auto}: ${placeWords[pin.place]}` : placeWords[botPlace];
  return <label className="screen-chip" title="Where this conversation works">
    <span className="sr-only">Where this conversation works</span>
    <select aria-label="Where this conversation works" value={value}
      onChange={(event) => void computerApi.setPin(bot.conversationId, event.target.value === "follow" ? null : event.target.value as Pin["place"]).catch((error: Error) => report(error.message))}>
      <option value="follow">{follow}</option>
      <option value="mac">This Mac, this chat only</option>
      <option value="sandbox">Private sandbox, this chat only</option>
      <option value="off">No computer, this chat only</option>
    </select>
  </label>;
}
