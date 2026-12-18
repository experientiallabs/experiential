import { useState } from "react";
import { Puzzle } from "lucide-react";
import type { PluginTarget } from "../../../../main/crew-features/plugins.js";
import { overlays } from "../../slots/overlays.js";
import { settingsSections } from "../../slots/settings.js";
import { sidebarSections } from "../../slots/sidebar.js";
import type { CrewView } from "../../slots/types.js";
import { AiAppsImport } from "./AiAppsImport.js";
import { choosePlugin, PluginsOverlay, targetName, usePlugins } from "./PluginsDialog.js";
import { openPlugins, plural, usePluginsScreen } from "./store.js";

export { AiAppsImport };

/** A row under the Library section: Plugins. */
sidebarSections.register({ id: "plugins", order: 51, render: () => <div className="plugins-library">
  <button className="crew-row share-library-row" onClick={() => openPlugins({ kind: "list" })}>
    <span className="share-library-icon" aria-hidden="true"><Puzzle size={15} /></span>
    <span className="crew-row-copy"><strong>Plugins</strong></span>
  </button>
</div> });

/** Settings → Plugins and imports: added plugins, adding one, and bringing things in from other AI apps. */
function PluginsSettings({ view }: { view: CrewView }) {
  const [list] = usePlugins(view);
  const [problem, setProblem] = useState("");
  const target: PluginTarget = { kind: "app" };
  return <div className="flex flex-col gap-8">
    <section className="settings-group" aria-label="Plugins">
      <h4>Plugins</h4>
      <div className="settings-card">
        {list?.map((plugin) => <div className="settings-row" key={plugin.id}>
          <div className="settings-row-copy">
            <span className="settings-row-title">{plugin.name}</span>
            <p>{targetName(view, plugin.target)} · {plugin.enabled ? `${plugin.skills.filter((skill) => skill.on).length} of ${plural(plugin.skills.length, "skill")} on` : "Off"}</p>
          </div>
          <div className="settings-row-control"><button type="button" className="button" onClick={() => openPlugins({ kind: "inspect", id: plugin.id })}>Manage</button></div>
        </div>)}
        <div className="settings-row">
          <div className="settings-row-copy">
            <span className="settings-row-title">Add a plugin</span>
            <p>Choose a plugin folder. Its skills start off; its hooks and agents are never added.</p>
          </div>
          <div className="settings-row-control"><button type="button" className="button" onClick={() => void choosePlugin(target, setProblem)}>Choose folder…</button></div>
        </div>
      </div>
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    </section>
    <section className="settings-group" aria-label="Bring things in">
      <h4>Bring things in</h4>
      <div className="settings-card"><AiAppsImport mode="settings" /></div>
    </section>
  </div>;
}

settingsSections.register({ id: "plugins", order: 55, label: "Plugins and imports", render: (view) => <PluginsSettings view={view} /> });

function Overlay({ view }: { view: CrewView }) {
  const screen = usePluginsScreen();
  return screen ? <PluginsOverlay view={view} screen={screen} /> : null;
}
overlays.register({ id: "plugins", render: (view) => <Overlay view={view} /> });
