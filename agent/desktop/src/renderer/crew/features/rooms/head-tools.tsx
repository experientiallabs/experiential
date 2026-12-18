import { Search } from "lucide-react";
import { requestChat, useFindState } from "../../chat/commands-bus.js";
import { MOD } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";

/** The find bar's toggle for the open conversation. Disabled while no chat of it is on screen (the feed alone). */
export function FindToggle({ conversationId }: { conversationId: string | undefined }) {
  const t = useT();
  const state = useFindState(conversationId);
  const label = t("rooms.find.open");
  return <button type="button" className="crew-head-button" aria-label={label} title={`${label} (${MOD}F)`} aria-pressed={state.open} disabled={!state.shown}
    onClick={() => requestChat({ type: state.open ? "close-find" : "find", conversationId })}><Search size={14} /></button>;
}
