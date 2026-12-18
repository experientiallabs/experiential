import type { ComputerPlace } from "./types.js";

/** A computer a run actually works on. */
export type Surface = "mac" | "sandbox";
/**
 * A conversation's pin: the user's choice for this chat (overrides the bot's Works on, "off"
 * included), or the bot's own choice under Auto (made with computer_select).
 */
export interface Pin { place: Exclude<ComputerPlace, "auto">; by: "user" | "bot" }

/** Where this conversation works, by precedence: the user's pin, else the bot's Works on (under Auto, its own pick). */
export function surfaceFor(botPlace: ComputerPlace, pin: Pin | undefined): { surface: Surface | null; auto: boolean } {
  if (pin?.by === "user") return { surface: pin.place === "off" ? null : pin.place, auto: false };
  if (botPlace === "auto") return { surface: pin && pin.place !== "off" ? pin.place : null, auto: true };
  return { surface: botPlace === "off" ? null : botPlace, auto: false };
}

/** Pins per conversation, kept in memory for the synchronous tool listing and saved on each change. */
export class Pins {
  private pins = new Map<string, Pin>();
  constructor(private readonly save: (pins: Record<string, Pin>) => Promise<void>) {}
  load(saved: Record<string, Pin>): void {
    this.pins = new Map(Object.entries(saved).filter(([, pin]) => pin && ["off", "mac", "sandbox"].includes(pin.place) && (pin.by === "user" || pin.by === "bot")));
  }
  get(conversationId: string): Pin | undefined { return this.pins.get(conversationId); }
  async set(conversationId: string, pin: Pin | null): Promise<void> {
    if (pin) this.pins.set(conversationId, pin); else this.pins.delete(conversationId);
    await this.save(Object.fromEntries(this.pins));
  }
}
