import { Button, SettingsRow, SettingsSection } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { ShortcutList } from "../../palette/ShortcutSheet.js";
import { resetTips } from "../../discovery/store.js";
import { requestChat } from "../../chat/commands-bus.js";

/**
 * Settings, Help: show the one-line tips again, and every keyboard shortcut of the window's one registry (the
 * same list Cmd/Ctrl+/ shows).
 */
export function HelpSettings() {
  const t = useT();
  return <>
    <SettingsSection>
      <SettingsRow title={t("discovery.tipsTitle")} description={t("discovery.tipsHint")}>
        <Button onClick={() => void resetTips().then(() => requestChat({ type: "toast", text: t("discovery.tipsBack") }), () => {})}>{t("discovery.showTips")}</Button>
      </SettingsRow>
    </SettingsSection>
    <SettingsSection title={t("tour.shortcuts")}>
      <div className="crew-shortcuts-help"><ShortcutList /></div>
    </SettingsSection>
  </>;
}
