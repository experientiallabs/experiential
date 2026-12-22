// Progressive exposure in the window: Settings > General > Show all features, and the panel's first hint.
// The host module is `main/crew-features/discovery.ts`; surfaces read `discovery/store.ts`.
import { SettingsSection as SettingsGroup } from "../../ui/index.js";
import { t, useT } from "../locales/use-locale.js";
import { overlays } from "../slots/overlays.js";
import { settingsSections } from "../slots/settings.js";
import { PanelNudge } from "../discovery/panel.js";
import { setShowAll, useDiscovery } from "../discovery/store.js";
import { SwitchRow } from "./shell/controls.js";

function ShowAllSettings() {
  const t = useT();
  const discovery = useDiscovery();
  // An install that shows everything (managed, tests) has nothing to switch.
  if (!discovery || discovery.hintsOff) return null;
  return <SettingsGroup>
    <SwitchRow title={t("discovery.showAll")} description={t("discovery.showAllHint")} checked={discovery.showAll} onChange={(on) => void setShowAll(on).catch(() => {})} />
  </SettingsGroup>;
}

settingsSections.register({ id: "discovery", get label() { return t("discovery.showAll"); }, rows: () => [t("discovery.showAll")], render: () => <ShowAllSettings /> });
overlays.register({ id: "discovery-panel", render: (view) => <PanelNudge key="discovery-panel" view={view} /> });
