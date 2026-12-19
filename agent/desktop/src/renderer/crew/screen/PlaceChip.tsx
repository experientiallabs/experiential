import { useEffect, useState } from "react";
import { Monitor, X } from "lucide-react";
import { useComposerMenu } from "../composer/accessory-menu.js";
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
 * Where this conversation works: a "+" menu row of the message box with the choices (following the
 * bot's Works on by default, or pinned to a computer or to none without changing the bot). While the
 * user has pinned it, a quiet chip in the box says so and clears it.
 */
export function PlaceChip({ bot, report }: { bot: CrewBot; report: (problem: string) => void }) {
  const t = useT();
  const pin = usePin(bot.conversationId);
  const botPlace = extensionOf<ComputerExtension>(bot, COMPUTER)?.place ?? "off";
  const shown = botPlace !== "off" || !!pin;
  const value = pin?.by === "user" ? pin.place : "follow";
  const follow = botPlace === "auto" && pin?.by === "bot" ? t("browser.screen.pin.autoPicked", { place: placeWord(pin.place) }) : placeWord(botPlace);
  const choose = (next: string) => void computerApi.setPin(bot.conversationId, next === "follow" ? null : next as Pin["place"]).catch((error: Error) => report(error.message));
  const options: { value: string; label: string }[] = [
    { value: "follow", label: follow }, { value: "mac", label: t("browser.screen.pin.macOnly") },
    { value: "sandbox", label: t("browser.screen.pin.sandboxOnly") }, { value: "off", label: t("browser.screen.pin.offOnly") },
  ];
  const inMenu = useComposerMenu("computer-place", shown ? [{ id: "computer-place", label: t("browser.screen.pin.where"), icon: <Monitor size={15} />,
    submenu: options.map((option) => ({ id: `computer-place-${option.value}`, label: option.label, checked: option.value === value, run: () => choose(option.value) })) }] : null, 120);
  if (!shown) return null;
  if (inMenu) {
    if (value === "follow") return null;
    const label = options.find((option) => option.value === value)?.label ?? "";
    return <span className="crew-mode-chip" title={t("browser.screen.pin.where")}><Monitor size={13} aria-hidden="true" />{label}
      <button type="button" aria-label={t("browser.screen.pin.clear")} title={t("browser.screen.pin.clear")} onClick={() => choose("follow")}><X size={12} /></button></span>;
  }
  return <label className="screen-chip" title={t("browser.screen.pin.where")}>
    <span className="sr-only">{t("browser.screen.pin.where")}</span>
    <select aria-label={t("browser.screen.pin.where")} value={value} onChange={(event) => choose(event.target.value)}>
      {options.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
    </select>
  </label>;
}
