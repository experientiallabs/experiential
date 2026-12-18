import { Button, SettingsRow, SettingsSection } from "../../../ui/index.js";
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
    <SettingsSection>
      <SettingsRow title={t("tour.replayTitle")} description={t("tour.replayHint")}>
        <Button onClick={() => tourRequests.set(tourRequests.get() + 1)}>{t("tour.replay")}</Button>
      </SettingsRow>
    </SettingsSection>
    <SettingsSection title={t("tour.shortcuts")}>
      <div className="crew-shortcuts-help"><ShortcutList /></div>
    </SettingsSection>
  </>;
}
