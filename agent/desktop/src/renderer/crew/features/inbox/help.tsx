import { SettingsGroup, SettingsRow } from "../../../components/SettingsSections.js";
import { useT } from "../../locales/use-locale.js";
import { ShortcutList } from "../../palette/ShortcutSheet.js";
import { tourRequests } from "./store.js";

/**
 * Settings, Help: replay the tour, and every keyboard shortcut of the window's one registry (the
 * same list Cmd/Ctrl+/ shows).
 */
export function HelpSettings() {
  const t = useT();
  return <>
    <SettingsGroup>
      <SettingsRow title={t("tour.replayTitle")} description={t("tour.replayHint")}>
        <button type="button" className="button" onClick={() => tourRequests.set(tourRequests.get() + 1)}>{t("tour.replay")}</button>
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title={t("tour.shortcuts")}>
      <div className="crew-shortcuts-help"><ShortcutList /></div>
    </SettingsGroup>
  </>;
}
