import { useEffect, useState } from "react";
import type { ComputerExtension, ComputerPlace, Pin } from "../../../main/crew/computer/api.js";
import type { CrewBot } from "../../../shared.js";
import { extensionOf, useCrewFeatureEvent } from "../view.js";
import { t, useT } from "../locales/use-locale.js";
import { COMPUTER, computerApi } from "./state.js";

/** A place in a few words, in the window's language. */
export const placeWord = (place: ComputerPlace): string => t(`browser.screen.pin.${place}`);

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
  const t = useT();
  const pin = usePin(bot.conversationId);
  const botPlace = extensionOf<ComputerExtension>(bot, COMPUTER)?.place ?? "off";
  if (botPlace === "off" && !pin) return null;
  const value = pin?.by === "user" ? pin.place : "follow";
  const follow = botPlace === "auto" && pin?.by === "bot" ? t("browser.screen.pin.autoPicked", { place: placeWord(pin.place) }) : placeWord(botPlace);
  return <label className="screen-chip" title={t("browser.screen.pin.where")}>
    <span className="sr-only">{t("browser.screen.pin.where")}</span>
    <select aria-label={t("browser.screen.pin.where")} value={value}
      onChange={(event) => void computerApi.setPin(bot.conversationId, event.target.value === "follow" ? null : event.target.value as Pin["place"]).catch((error: Error) => report(error.message))}>
      <option value="follow">{follow}</option>
      <option value="mac">{t("browser.screen.pin.macOnly")}</option>
      <option value="sandbox">{t("browser.screen.pin.sandboxOnly")}</option>
      <option value="off">{t("browser.screen.pin.offOnly")}</option>
    </select>
  </label>;
}
