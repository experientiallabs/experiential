import { useState } from "react";
import { Puzzle } from "lucide-react";
import type { PluginTarget } from "../../../../main/crew-features/plugins.js";
import { overlays } from "../../slots/overlays.js";
import { settingsSections } from "../../slots/settings.js";
import { LibraryRow } from "../share/index.js";
import { libraryRows } from "../share/store.js";
import type { CrewView } from "../../slots/types.js";
import { AiAppsImport } from "./AiAppsImport.js";
import { choosePlugin, PluginsOverlay, targetName, usePlugins } from "./PluginsDialog.js";
import { openPlugins, usePluginsScreen } from "./store.js";
import { t, useT } from "../../locales/use-locale.js";

export { AiAppsImport };

/** A row of the Library section: Plugins. */
function PluginsRow() {
  const t = useT();
  return <LibraryRow icon={<Puzzle size={15} />} label={t("sharing.plugins.title")} open={() => openPlugins({ kind: "list" })} />;
}
libraryRows.register({ id: "plugins", render: () => <PluginsRow /> });

/** Settings → Plugins and imports: added plugins, adding one, and bringing things in from other AI apps. */
function PluginsSettings({ view }: { view: CrewView }) {
  const t = useT();
  const [list] = usePlugins(view);
  const [problem, setProblem] = useState("");
  const target: PluginTarget = { kind: "app" };
  return <div className="flex flex-col gap-8">
    <section className="settings-group" aria-label={t("sharing.plugins.title")}>
      <h4>{t("sharing.plugins.title")}</h4>
      <div className="settings-card">
        {list?.map((plugin) => <div className="settings-row" key={plugin.id}>
          <div className="settings-row-copy">
            <span className="settings-row-title">{plugin.name}</span>
            <p>{targetName(view, plugin.target)} · {plugin.enabled ? t("sharing.plugins.onOf", { on: plugin.skills.filter((skill) => skill.on).length, count: plugin.skills.length }) : t("sharing.plugins.off")}</p>
          </div>
          <div className="settings-row-control"><button type="button" className="button" onClick={() => openPlugins({ kind: "inspect", id: plugin.id })}>{t("sharing.plugins.manage")}</button></div>
        </div>)}
        <div className="settings-row">
          <div className="settings-row-copy">
            <span className="settings-row-title">{t("sharing.plugins.addTitle")}</span>
            <p>{t("sharing.plugins.addLine")}</p>
          </div>
          <div className="settings-row-control"><button type="button" className="button" onClick={() => void choosePlugin(target, setProblem)}>{t("sharing.chooseFolder")}</button></div>
        </div>
      </div>
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    </section>
    <section className="settings-group" aria-label={t("sharing.plugins.bringIn")}>
      <h4>{t("sharing.plugins.bringIn")}</h4>
      <div className="settings-card"><AiAppsImport mode="settings" /></div>
    </section>
  </div>;
}

settingsSections.register({ id: "plugins", order: 55, get label() { return t("sharing.plugins.section"); }, render: (view) => <PluginsSettings view={view} /> });

function Overlay({ view }: { view: CrewView }) {
  const screen = usePluginsScreen();
  return screen ? <PluginsOverlay view={view} screen={screen} /> : null;
}
overlays.register({ id: "plugins", render: (view) => <Overlay view={view} /> });
