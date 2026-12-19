import type { CapabilityChange } from "../../../../connector-capabilities.js";
import type { PluginReview } from "../../../../main/crew-features/plugins.js";
import { useT } from "../../locales/use-locale.js";

/** One line per change in what a server runs, reaches or receives; names only. */
export function useCapabilityLines(): (changes: readonly CapabilityChange[]) => string[] {
  const t = useT();
  return (changes) => changes.flatMap((change): string[] => {
    switch (change.kind) {
      case "command": return [t("security.plugin.runs", { command: change.after })];
      case "url": return [t("security.plugin.connects", { url: change.after })];
      case "env": return [...change.added.length ? [t("security.delta.envAdded", { names: change.added.join(", ") })] : [], ...change.removed.length ? [t("security.delta.envRemoved", { names: change.removed.join(", ") })] : []];
      case "headers": return [...change.added.length ? [t("security.delta.headersAdded", { names: change.added.join(", ") })] : [], ...change.removed.length ? [t("security.delta.headersRemoved", { names: change.removed.join(", ") })] : []];
    }
  });
}

/** What an update changes against the added version, before anything is applied. Nothing here runs. */
export function PluginUpgradeChanges({ upgrade }: { upgrade: NonNullable<PluginReview["upgrade"]> }) {
  const t = useT();
  const lines = useCapabilityLines();
  const { skills, servers } = upgrade;
  const none = !skills.added.length && !skills.changed.length && !skills.removed.length && !servers.length;
  return <section className="flex flex-col gap-1" aria-label={t("security.plugin.changesHead")}>
    <h3>{t("security.plugin.changesHead")}</h3>
    <div className="share-list plugins-upgrade">
      {none && <p className="text-xs text-muted">{t("security.plugin.noChanges")}</p>}
      {skills.added.length > 0 && <p>{t("security.plugin.skillsAdded", { names: skills.added.join(", ") })}</p>}
      {skills.changed.length > 0 && <p className="share-attention">{t("security.plugin.skillsChanged", { names: skills.changed.join(", ") })}</p>}
      {skills.removed.length > 0 && <p>{t("security.plugin.skillsRemoved", { names: skills.removed.join(", ") })}</p>}
      {servers.map((server) => <div key={server.name} className="share-row-copy">
        <strong>{server.kind === "new" ? t("security.plugin.serverNew", { name: server.name }) : server.kind === "removed" ? t("security.plugin.serverRemoved", { name: server.name }) : t("security.plugin.serverChanged", { name: server.name })}</strong>
        {server.kind === "changed" && lines(server.changes).map((line) => <span key={line} className="plugins-where">{line}</span>)}
      </div>)}
    </div>
  </section>;
}
