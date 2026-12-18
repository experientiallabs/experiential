import { useEffect, useState } from "react";
import { ChevronRight } from "lucide-react";
import type { InstalledPlugin, PluginReview, PluginsApi, PluginTarget } from "../../../../main/crew-features/plugins.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { messageOf, Problem, ShareDialog } from "../share/ShareDialog.js";
import { openPlugins, plural, type PluginsScreen } from "./store.js";

const api = crewFeature<PluginsApi>("plugins");

/** "Every bot" or the bot's name. */
export function targetName(view: CrewView, target: PluginTarget): string {
  if (target.kind === "app") return "Every bot";
  return view.roster.bots.find((bot) => bot.id === target.botId)?.name ?? "A removed bot";
}

/** The installed plugins, kept fresh from the host's change events. */
export function usePlugins(view: CrewView): [InstalledPlugin[] | null, () => void] {
  const [list, setList] = useState<InstalledPlugin[] | null>(null);
  const load = () => { void api.list().then(setList, (error) => view.report(messageOf(error))); };
  useEffect(load, []);
  useCrewFeatureEvent("plugins", "changed", load);
  return [list, load];
}

/** Where a new plugin's skills go: every bot (the app's library) or one bot. */
function TargetPicker({ view, target, change, disabled }: { view: CrewView; target: PluginTarget; change: (target: PluginTarget) => void; disabled?: boolean }) {
  const value = target.kind === "app" ? "app" : target.botId;
  return <label className="plugins-target">
    <span>Skills go to</span>
    <select className="plugins-select" value={value} disabled={disabled} onChange={(event) => change(event.target.value === "app" ? { kind: "app" } : { kind: "bot", botId: event.target.value })}>
      <option value="app">Every bot</option>
      {view.roster.bots.map((bot) => <option key={bot.id} value={bot.id}>{bot.name}</option>)}
    </select>
  </label>;
}

/** Opens the folder picker and, when a folder is chosen, its review. */
export async function choosePlugin(target: PluginTarget, report: (message: string) => void): Promise<void> {
  try {
    const opened = await api.choose(target);
    if (opened) openPlugins({ kind: "review", token: opened.token, review: opened.review, target });
  } catch (error) { report(messageOf(error)); }
}

function PluginList({ view, close }: { view: CrewView; close: () => void }) {
  const [list] = usePlugins(view);
  const [target, setTarget] = useState<PluginTarget>({ kind: "app" });
  const [problem, setProblem] = useState("");
  return <ShareDialog title="Plugins" close={close} footer={<>
    <TargetPicker view={view} target={target} change={setTarget} />
    <button type="button" className="button primary" onClick={() => void choosePlugin(target, setProblem)}>Add plugin…</button>
  </>}>
    <p className="share-lede">A plugin folder brings skills, commands a person runs, and MCP servers. Nothing in it runs.</p>
    {list && list.length === 0 && <p className="text-xs text-muted">No plugins yet.</p>}
    {list && list.length > 0 && <div className="share-list" aria-label="Added plugins">
      {list.map((plugin) => {
        const on = plugin.skills.filter((skill) => skill.on).length;
        return <button type="button" key={plugin.id} className="plugins-row" onClick={() => openPlugins({ kind: "inspect", id: plugin.id })}>
          <span className="share-row-copy">
            <strong>{plugin.name}{plugin.version && <span className="plugins-version"> {plugin.version}</span>}</strong>
            <span>{targetName(view, plugin.target)} · {plugin.enabled ? `${on} of ${plural(plugin.skills.length, "skill")} on` : "Off"}</span>
          </span>
          <ChevronRight size={15} className="text-muted" aria-hidden="true" />
        </button>;
      })}
    </div>}
    <Problem text={problem} />
  </ShareDialog>;
}

/** The review before anything is added: what each part becomes, and what stays out. */
function PluginReviewDialog({ view, token, review, target, close }: { view: CrewView; token: string; review: PluginReview; target: PluginTarget; close: () => void }) {
  const [current, setCurrent] = useState({ token, review, target });
  const [on, setOn] = useState<Set<string>>(new Set());
  const [servers, setServers] = useState<Set<string>>(new Set(review.servers.filter((server) => server.spec).map((server) => server.name)));
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [problems, setProblems] = useState<string[] | null>(null);
  const { review: plan } = current;
  const usable = [...plan.skills, ...plan.commands].filter((skill) => !skill.error);
  const toggle = (set: Set<string>, name: string, value: boolean) => { const next = new Set(set); if (value) next.add(name); else next.delete(name); return next; };

  async function retarget(next: PluginTarget) {
    setBusy(true); setProblem("");
    try { const opened = await api.retarget(current.token, next); setCurrent({ token: opened.token, review: opened.review, target: next }); }
    catch (error) { setProblem(messageOf(error)); }
    finally { setBusy(false); }
  }
  async function add() {
    setBusy(true); setProblem("");
    try {
      const outcome = await api.install(current.token, { target: current.target, skills: [...on], servers: [...servers] });
      if (outcome.problems.length) setProblems(outcome.problems);
      else openPlugins({ kind: "inspect", id: outcome.plugin.id });
    } catch (error) { setProblem(messageOf(error)); }
    finally { setBusy(false); }
  }

  if (problems) return <ShareDialog title={`Added ${plan.name}`} close={close} footer={<button type="button" className="button primary" onClick={() => openPlugins({ kind: "list" })}>Done</button>}>
    <div className="share-done" role="status"><strong>Added, with {plural(problems.length, "problem")}.</strong></div>
    <ul className="plugins-problems">{problems.map((line) => <li key={line}>{line}</li>)}</ul>
  </ShareDialog>;

  const row = (skill: PluginReview["skills"][number]) => <div className="share-row" key={`${skill.kind}-${skill.name}`}>
    <span className="share-row-copy">
      <strong>{skill.kind === "command" ? `/${skill.name}` : skill.name}</strong>
      {skill.description && <span>{skill.description}</span>}
      {skill.otherFiles > 0 && <span>Will not be added: {plural(skill.otherFiles, "other file")} beside its instructions.</span>}
      {skill.usesPluginFiles && <span className="share-attention">Uses other files of the plugin, which stay out.</span>}
      {skill.error && <span className="share-attention">Not added: {skill.error}</span>}
    </span>
    {!skill.error && <label className="plugins-check"><input type="checkbox" checked={on.has(skill.name)} aria-label={`Turn on ${skill.name}`} onChange={(event) => setOn(toggle(on, skill.name, event.target.checked))} />{on.has(skill.name) ? "On" : "Starts off"}</label>}
  </div>;

  return <ShareDialog title={`Add the plugin ${plan.name}?`} back={() => openPlugins({ kind: "list" })} close={close} footer={<>
    <TargetPicker view={view} target={current.target} change={(next) => void retarget(next)} disabled={busy} />
    <button type="button" className="button" onClick={close}>Cancel</button>
    <button type="button" className="button primary" disabled={busy || (!usable.length && !servers.size)} onClick={() => void add()}>{busy ? "Adding…" : "Add plugin"}</button>
  </>}>
    {(plan.description || plan.version) && <p className="share-lede">{[plan.version && `Version ${plan.version}.`, plan.description].filter(Boolean).join(" ")}</p>}
    {plan.skills.length > 0 && <section className="flex flex-col gap-1" aria-label="Skills"><h3>{plural(plan.skills.length, "skill")}</h3><div className="share-list">{plan.skills.map(row)}</div></section>}
    {plan.commands.length > 0 && <section className="flex flex-col gap-1" aria-label="Commands">
      <h3>{plural(plan.commands.length, "command")}, only a person runs these</h3><div className="share-list">{plan.commands.map(row)}</div>
    </section>}
    {!plan.skills.length && !plan.commands.length && <p className="text-xs text-muted">This plugin has no skills or commands.</p>}
    {plan.servers.length > 0 && <section className="flex flex-col gap-1" aria-label="MCP servers">
      <h3>{plural(plan.servers.length, "MCP server")}, added switched off</h3>
      <div className="share-list">{plan.servers.map((server) => <div className="share-row" key={server.name}>
        <span className="share-row-copy">
          <strong>{server.name}</strong>
          {server.where && <span className="plugins-where">{server.where}</span>}
          {server.error && <span className="share-attention">Not added: {server.error}</span>}
        </span>
        {server.spec && <label className="plugins-check"><input type="checkbox" checked={servers.has(server.name)} aria-label={`Add ${server.name}`} onChange={(event) => setServers(toggle(servers, server.name, event.target.checked))} />Add</label>}
      </div>)}</div>
    </section>}
    {plan.notAdded.length > 0 && <section className="flex flex-col gap-1" aria-label="Not added">
      <h3>Not added, bots can't use these</h3>
      <div className="share-list">{plan.notAdded.map((part) => <div className="share-row" key={part.kind}>
        <span className="share-row-copy"><strong>{part.kind === "agents" ? "Agents" : "Hooks"}</strong><span>{part.names.join(", ")}</span></span>
      </div>)}</div>
    </section>}
    {plan.leftOut > 0 && <p className="text-xs text-muted">{plural(plan.leftOut, "file")} left out: links, very large files or folders too deep.</p>}
    <Problem text={problem} />
  </ShareDialog>;
}

/** One added plugin: its switches, where its skills go, and removal. */
function PluginInspector({ view, id, close }: { view: CrewView; id: string; close: () => void }) {
  const [list] = usePlugins(view);
  const [problem, setProblem] = useState("");
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const plugin = list?.find((entry) => entry.id === id);
  const run = async (action: () => Promise<unknown>) => {
    setBusy(true); setProblem("");
    try { await action(); } catch (error) { setProblem(messageOf(error)); } finally { setBusy(false); }
  };
  if (list && !plugin) return <ShareDialog title="Plugin" back={() => openPlugins({ kind: "list" })} close={close}><p className="text-xs text-muted">This plugin is no longer added.</p></ShareDialog>;
  if (!plugin) return null;
  const anyOn = plugin.skills.some((skill) => skill.on);
  return <ShareDialog title={plugin.name} back={() => openPlugins({ kind: "list" })} close={close} footer={confirming ? <>
    <span className="mr-auto text-xs text-muted">Removes its skills. Connectors it added stay in Apps.</span>
    <button type="button" className="button" onClick={() => setConfirming(false)}>Keep</button>
    <button type="button" className="button plugins-danger" disabled={busy} onClick={() => void run(async () => { await api.remove(plugin.id); openPlugins({ kind: "list" }); })}>Remove plugin</button>
  </> : <button type="button" className="button mr-auto" onClick={() => setConfirming(true)}>Remove plugin…</button>}>
    {plugin.description && <p className="share-lede">{plugin.description}</p>}
    <label className="plugins-master">
      <span className="share-row-copy"><strong>Use this plugin</strong><span>Its skills go to {plugin.target.kind === "app" ? "every bot" : targetName(view, plugin.target)}.</span></span>
      <input type="checkbox" role="switch" className="browser-access-switch flex-none" aria-label="Use this plugin" checked={plugin.enabled && anyOn} disabled={busy}
        onChange={(event) => void run(() => api.setEnabled(plugin.id, event.target.checked))} />
    </label>
    {!anyOn && <p className="text-xs text-muted">All its skills are off. Turn one on first.</p>}
    <section className="flex flex-col gap-1" aria-label="Plugin skills">
      <h3>Skills: {plugin.skills.length}</h3>
      <div className="share-list">{plugin.skills.map((skill) => <label className="share-row cursor-pointer" key={skill.name}>
        <span className="share-row-copy">
          <strong>{skill.kind === "command" ? `/${skill.name}` : skill.name}</strong>
          <span>{skill.kind === "command" ? "Only a person runs this" : skill.description}</span>
          {skill.problem && <span className="share-attention">{skill.problem}</span>}
        </span>
        <input type="checkbox" role="switch" className="browser-access-switch flex-none" aria-label={`${skill.name} on`} checked={skill.on} disabled={busy}
          onChange={(event) => void run(() => api.setSkill(plugin.id, skill.name, event.target.checked))} />
      </label>)}</div>
    </section>
    {plugin.connectors.length > 0 && <p className="text-xs leading-5 text-muted">Added switched off in Apps: {plugin.connectors.join(", ")}.</p>}
    {plugin.notAdded.length > 0 && <p className="text-xs leading-5 text-muted">Not added: {plugin.notAdded.map((part) => `${part.kind} (${part.names.join(", ")})`).join("; ")}.</p>}
    <Problem text={problem} />
  </ShareDialog>;
}

export function PluginsOverlay({ view, screen }: { view: CrewView; screen: PluginsScreen }) {
  const close = () => openPlugins(null);
  switch (screen.kind) {
    case "list": return <PluginList key="list" view={view} close={close} />;
    case "inspect": return <PluginInspector key={screen.id} view={view} id={screen.id} close={close} />;
    case "review": return <PluginReviewDialog key={screen.token} view={view} token={screen.token} review={screen.review} target={screen.target} close={close} />;
  }
}
