import { useEffect, useState } from "react";
import type { AppFindings, ImportResult, PluginsApi } from "../../../../main/crew-features/plugins.js";
import { crewFeature } from "../../view.js";
import { messageOf } from "../share/ShareDialog.js";
import { useT } from "../../locales/use-locale.js";

const api = crewFeature<PluginsApi>("plugins");

/**
 * Brings skills and MCP servers in from other AI apps on this computer. In Settings it waits for
 * "Look"; as a first-run step (`mode="onboarding"`) it looks at once and offers Skip.
 */
export function AiAppsImport({ mode = "settings", onDone }: { mode?: "settings" | "onboarding"; onDone?: (result: ImportResult | null) => void }) {
  const t = useT();
  const [found, setFound] = useState<AppFindings[] | null>(null);
  const [looking, setLooking] = useState(false);
  const [chosen, setChosen] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ImportResult | null>(null);
  const [problem, setProblem] = useState("");

  async function look() {
    setLooking(true); setProblem(""); setResult(null);
    try {
      const groups = await api.aiApps();
      setFound(groups);
      setChosen(new Set(groups.flatMap((group) => [
        ...group.skills.filter((skill) => skill.state === "new").map((skill) => `skill:${skill.name}`),
        ...group.tools.filter((tool) => tool.state === "new").map((tool) => `tool:${tool.name}`),
      ])));
    } catch (error) { setProblem(messageOf(error)); }
    finally { setLooking(false); }
  }
  useEffect(() => { if (mode === "onboarding") void look(); }, []);

  async function bring() {
    setBusy(true); setProblem("");
    const keys = [...chosen];
    try {
      const done = await api.importAiApps({ skills: keys.filter((key) => key.startsWith("skill:")).map((key) => key.slice(6)), tools: keys.filter((key) => key.startsWith("tool:")).map((key) => key.slice(5)) });
      setResult(done);
      setFound(null);
      onDone?.(done);
    } catch (error) { setProblem(messageOf(error)); }
    finally { setBusy(false); }
  }

  const fresh = found?.reduce((total, group) => total + [...group.skills, ...group.tools].filter((item) => item.state === "new").length, 0) ?? 0;
  const toggle = (key: string, on: boolean) => setChosen((current) => { const next = new Set(current); if (on) next.add(key); else next.delete(key); return next; });
  const check = (key: string, label: string, state: "new" | "present" | "conflict") => state === "new"
    ? <input type="checkbox" className="flex-none" aria-label={t("sharing.ai.bringNamed", { name: label })} checked={chosen.has(key)} onChange={(event) => toggle(key, event.target.checked)} />
    : <span className="plugins-state">{t(state === "present" ? "sharing.ai.present" : "sharing.ai.conflict")}</span>;

  const brought = (done: ImportResult) => {
    const skills = done.skillsAdded.length ? t("sharing.count.skill", { count: done.skillsAdded.length }) : "";
    const servers = done.toolsAdded.length ? t("sharing.count.mcpServer", { count: done.toolsAdded.length }) : "";
    return skills && servers ? t("sharing.and", { first: skills, second: servers }) : skills || servers;
  };
  return <div className="flex flex-col gap-3" aria-label={t("sharing.ai.title")}>
    {!found && !result && mode === "settings" && <div className="settings-row">
      <div className="settings-row-copy">
        <span className="settings-row-title">{t("sharing.ai.title")}</span>
        <p>{t("sharing.ai.line")}</p>
      </div>
      <div className="settings-row-control"><button type="button" className="button" disabled={looking} onClick={() => void look()}>{looking ? t("sharing.ai.looking") : t("sharing.ai.look")}</button></div>
    </div>}
    {looking && mode === "onboarding" && <p className="text-xs text-muted" role="status">{t("sharing.ai.looking")}</p>}
    {found && fresh === 0 && <p className="text-xs text-muted" role="status">{t("sharing.ai.nothingNew")}</p>}
    {found && found.length > 0 && <div className="plugins-found">
      {found.map((group) => <section key={group.app} aria-label={group.label} className="flex flex-col">
        <h4 className="plugins-app">{group.label}</h4>
        <div className="share-list">
          {group.skills.map((skill) => <label key={`s-${skill.name}`} className="share-row cursor-pointer">
            <span className="share-row-copy">
              <strong>{skill.name}</strong>
              <span>{skill.leftOut > 0 ? t("sharing.ai.skillLeft", { count: skill.leftOut }) : t("sharing.ai.skill")}</span>
            </span>
            {check(`skill:${skill.name}`, skill.name, skill.state)}
          </label>)}
          {group.tools.map((tool) => <label key={`t-${tool.name}`} className="share-row cursor-pointer">
            <span className="share-row-copy">
              <strong>{tool.name}</strong>
              <span className="plugins-where">{[t("sharing.ai.server"), tool.where, tool.needsValues ? t("sharing.ai.values", { count: tool.needsValues }) : ""].filter(Boolean).join(", ")}</span>
            </span>
            {check(`tool:${tool.name}`, tool.name, tool.state)}
          </label>)}
        </div>
      </section>)}
    </div>}
    {result && <div role="status" className="flex flex-col gap-1 text-xs leading-5">
      <span className="font-medium">{result.skillsAdded.length || result.toolsAdded.length
        ? t("sharing.ai.brought", { what: brought(result) })
        : t("sharing.ai.nothing")}</span>
      {result.skillsAdded.length > 0 && <span className="text-muted">{t("sharing.ai.skillsCopied")}</span>}
      {result.toolsAdded.length > 0 && <span className="text-muted">{t("sharing.ai.serversOff")}</span>}
      {result.skipped.map((entry) => <span key={entry.name} className="text-muted">{entry.name}: {entry.reason}</span>)}
    </div>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    {(found || mode === "onboarding") && !result && <div className="flex flex-wrap items-center justify-end gap-2">
      {mode === "onboarding" && <button type="button" className="button" onClick={() => onDone?.(null)}>{t("sharing.skip")}</button>}
      {mode === "settings" && found && <button type="button" className="button" onClick={() => setFound(null)}>{t("common.cancel")}</button>}
      {found && fresh > 0 && <button type="button" className="button primary" disabled={busy || !chosen.size} onClick={() => void bring()}>{busy ? t("sharing.ai.bringing") : t("sharing.ai.bring")}</button>}
    </div>}
  </div>;
}
