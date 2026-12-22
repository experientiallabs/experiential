import { PanelLeft, Settings } from "lucide-react";
import { openSettings } from "../../../components/SettingsDialog.js";
import { IconButton } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useAppearance } from "./api.js";

/**
 * The compact frame's 40px bar across the window's top: it drags the window, and holds the sidebar
 * toggle, the open chat's name and Settings. Only while the compact frame is on.
 */
export function WindowBar({ view }: { view: CrewView }) {
  const t = useT();
  const status = useAppearance();
  if (status?.prefs.windowFrame !== "compact") return null;
  const name = view.bot?.name ?? view.channel?.name ?? "";
  return <div className="crew-window-bar" role="toolbar" aria-label={t("appearance.frame.bar")}>
    <IconButton size={24} label={t("appearance.menu.toggleSidebar")} icon={<PanelLeft size={15} />} onClick={() => document.getElementById("conversation-sidebar-toggle")?.click()} />
    <span className="crew-window-bar-title">{name}</span>
    <IconButton size={24} label={t("settings.title")} icon={<Settings size={15} />} onClick={() => openSettings("general")} />
  </div>;
}
