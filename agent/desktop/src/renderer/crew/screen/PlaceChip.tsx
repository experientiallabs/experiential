import { useEffect, useState } from "react";
import type { ComputerExtension, ComputerPlace, Pin } from "../../../main/crew/computer/api.js";
import type { CrewBot } from "../../../shared.js";
import { Select } from "../../ui/index.js";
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
  return <Select variant="chip" className="screen-chip" label={t("browser.screen.pin.where")} value={value}
    onChange={(next) => void computerApi.setPin(bot.conversationId, next === "follow" ? null : next).catch((error: Error) => report(error.message))}
    options={[{ value: "follow" as const, label: follow }, { value: "mac" as const, label: t("browser.screen.pin.macOnly") },
      { value: "sandbox" as const, label: t("browser.screen.pin.sandboxOnly") }, { value: "off" as const, label: t("browser.screen.pin.offOnly") }]} />;
}
