import { useEffect, useState, type ReactNode } from "react";
import { Brain, X } from "lucide-react";
import type { DesktopModel } from "../../../shared.js";
import type { MenuEntry } from "../../ui/index.js";
import { effortsFor } from "../../../model-efforts.js";
import { effortLabel } from "../settings-panel/ModelSection.js";
import { requestChat } from "../chat/commands-bus.js";
import { t } from "../locales/use-locale.js";

const KEY = "crew-effort:";
const read = (key: string) => { try { return localStorage.getItem(`${KEY}${key}`); } catch { return null; } };

/**
 * A chat's own reasoning effort, kept on this device like its own model: a "+" menu row with the efforts
 * the answering model offers, and a chip while one is chosen. The bot's own setting is left alone; a
 * choice made while the bot works applies from the next message.
 */
export function useChatEffort(draftKey: string, model: DesktopModel | undefined, working: boolean): { effort: string | null; entry: MenuEntry | null; chip: ReactNode } {
  const [saved, setSaved] = useState(() => read(draftKey));
  useEffect(() => setSaved(read(draftKey)), [draftKey]);
  const offered = effortsFor(model);
  const effort = saved && offered.some((entry) => entry === saved) ? saved : null;
  const choose = (next: string | null) => {
    setSaved(next);
    try { if (next) localStorage.setItem(`${KEY}${draftKey}`, next); else localStorage.removeItem(`${KEY}${draftKey}`); } catch { /* Kept for this session. */ }
    if (working) requestChat({ type: "toast", text: t("chatActions.effort.next") });
  };
  if (!offered.length) return { effort: null, entry: null, chip: null };
  const entry: MenuEntry = { id: "effort", label: t("shellui.settings.row.reasoningEffort"), icon: <Brain size={15} />, run: () => {},
    submenu: [{ id: "effort-auto", label: t("chatActions.effort.bots"), checked: effort === null, run: () => choose(null) },
      ...offered.map((value): MenuEntry => ({ id: `effort-${value}`, label: effortLabel(value), checked: effort === value, run: () => choose(value) }))] };
  const chip = effort ? <span className="crew-mode-chip"><Brain size={13} aria-hidden="true" />{t("chatActions.effort.chip", { effort: effortLabel(effort as Parameters<typeof effortLabel>[0]) })}
    <button type="button" aria-label={t("chatActions.effort.clear")} onClick={() => choose(null)}><X size={12} /></button></span> : null;
  return { effort, entry, chip };
}
