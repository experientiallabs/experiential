import { useId, useState } from "react";
import { voiceApi, problemText } from "../features/voice/api.js";
import { useT } from "../locales/use-locale.js";

/** The most a direction may say; the host refuses longer ones. */
export const DIRECTION_MAX = 400;

/**
 * N-1155: a picture made by the gateway's image model from an optional direction, through the
 * voice and media feature's image path (the bot's own picture model). Needs a saved bot.
 */
export function AvatarGenerate({ botId, name, use }: { botId: string; name: string; use(dataUrl: string): void }) {
  const t = useT();
  const [direction, setDirection] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const label = useId();
  async function generate() {
    setBusy(true); setProblem("");
    // An empty direction still asks for a picture: the same idea the placeholder shows.
    const asked = direction.trim() || `a calm navigator inspired by ${name || "this assistant"}`;
    try { use(await voiceApi.generateAvatar(botId, asked)); setDirection(""); }
    catch (error) { setProblem(problemText(error)); }
    finally { setBusy(false); }
  }
  return <form className="crew-look-group" aria-labelledby={label} onSubmit={(event) => { event.preventDefault(); if (!busy) void generate(); }}>
    <span id={label} className="crew-look-label">{t("rosterCross.avatarGenerateTitle")}</span>
    <textarea className="crew-input crew-avatar-direction" rows={2} maxLength={DIRECTION_MAX} value={direction} disabled={busy}
      aria-label={t("rosterCross.avatarDirection")} placeholder={t("rosterCross.avatarPlaceholder", { name: name || "?" })}
      onChange={(event) => setDirection(event.target.value.slice(0, DIRECTION_MAX))} />
    <span className="crew-avatar-direction-foot">
      <span className="text-xs text-muted" aria-live="polite">{direction.length}/{DIRECTION_MAX}</span>
      <button type="submit" className="button" disabled={busy}>{busy ? t("rosterCross.avatarGenerating") : t("rosterCross.avatarGenerate")}</button>
    </span>
    {problem && <p role="alert" className="crew-settings-error">{problem}</p>}
  </form>;
}
