import { useEffect, useState } from "react";
import { ChevronRight, Puzzle } from "lucide-react";
import type { InstalledPlugin, PluginReview, PluginsApi, PluginTarget } from "../../../../main/crew-features/plugins.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { messageOf, Problem, ShareDialog } from "../share/ShareDialog.js";
import { closePluginDialog, openPlugins, usePluginsScreen } from "./store.js";
import { PageShell } from "../../workspace/PageShell.js";
import { Button, EmptyState, Select, Switch } from "../../../ui/index.js";
import { t, useT } from "../../locales/use-locale.js";
import { PluginUpgradeChanges } from "./PluginUpgrade.js";

const api = crewFeature<PluginsApi>("plugins");

/** "Every bot" or the bot's name. */
export function targetName(view: CrewView, target: PluginTarget): string {
  if (target.kind === "app") return t("sharing.plugins.everyBot");
  return view.roster.bots.find((bot) => bot.id === target.botId)?.name ?? t("sharing.plugins.removedBot");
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
function TargetPicker({ view, target, change, disabled, chip }: { view: CrewView; target: PluginTarget; change: (target: PluginTarget) => void; disabled?: boolean; chip?: boolean }) {
  const t = useT();
  const value = target.kind === "app" ? "app" : target.botId;
  return <div className="plugins-target">
    <span aria-hidden="true">{t("sharing.plugins.skillsGoTo")}</span>
    <Select label={t("sharing.plugins.skillsGoTo")} value={value} disabled={disabled} className="plugins-select" variant={chip ? "chip" : "field"}
      onChange={(next) => change(next === "app" ? { kind: "app" } : { kind: "bot", botId: next })}
      options={[{ value: "app", label: t("sharing.plugins.everyBot") }, ...view.roster.bots.map((bot) => ({ value: bot.id, label: bot.name }))]} />
  </div>;
}

/** Opens the folder picker and, when a folder is chosen, its review. */
export async function choosePlugin(target: PluginTarget, report: (message: string) => void): Promise<void> {
  try {
    const opened = await api.choose(target);
    if (opened) openPlugins({ kind: "review", token: opened.token, review: opened.review, target });
  } catch (error) { report(messageOf(error)); }
}

/** Plugins, a Workspace page: the added plugins; one opens its inspector, Add opens a folder and its review. */
function PluginsPage({ view, covered }: { view: CrewView; covered: boolean }) {
  const t = useT();
  const [list] = usePlugins(view);
  const [target, setTarget] = useState<PluginTarget>({ kind: "app" });
  const [problem, setProblem] = useState("");
  const add = <Button size="sm" variant="primary" onClick={() => void choosePlugin(target, setProblem)}>{t("sharing.plugins.addAction")}</Button>;
  const actions = list?.length ? <><TargetPicker view={view} target={target} change={setTarget} chip />{add}</> : undefined;
  return <PageShell title={t("sharing.plugins.title")} actions={actions} close={() => openPlugins(null)} layered={covered}>
    {list && list.length === 0 && <EmptyState layout="page" icon={<Puzzle size={20} />} action={add}>{t("sharing.plugins.lede")}</EmptyState>}
    {list && list.length > 0 && <div className="share-list" aria-label={t("sharing.plugins.added")}>
      {list.map((plugin) => {
        const on = plugin.skills.filter((skill) => skill.on).length;
        return <button type="button" key={plugin.id} className="plugins-row" onClick={() => openPlugins({ kind: "inspect", id: plugin.id })}>
          <span className="share-row-copy">
            <strong>{plugin.name}{plugin.version && <span className="plugins-version"> {plugin.version}</span>}</strong>
            <span>{targetName(view, plugin.target)} · {plugin.enabled ? t("sharing.plugins.onOf", { on, count: plugin.skills.length }) : t("sharing.plugins.off")}</span>
          </span>
          <ChevronRight size={15} className="text-muted rtl:-scale-x-100" aria-hidden="true" />
        </button>;
      })}
    </div>}
    <Problem text={problem} />
  </PageShell>;
}

/** The review before anything is added: what each part becomes, and what stays out. */
function PluginReviewDialog({ view, token, review, target, close }: { view: CrewView; token: string; review: PluginReview; target: PluginTarget; close: () => void }) {
  const t = useT();
  const [current, setCurrent] = useState({ token, review, target });
  const [on, setOn] = useState<Set<string>>(new Set());
  // A server is a program or an address from someone else: the person opts in to each, after reading what it gets.
  const [servers, setServers] = useState<Set<string>>(new Set());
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

  if (problems) return <ShareDialog title={t("sharing.plugins.addedTitle", { name: plan.name })} close={close} footer={<button type="button" className="button primary" onClick={() => openPlugins({ kind: "list" })}>{t("sharing.done")}</button>}>
    <div className="share-done" role="status"><strong>{t("sharing.plugins.problems", { count: problems.length })}</strong></div>
    <ul className="plugins-problems">{problems.map((line) => <li key={line}>{line}</li>)}</ul>
  </ShareDialog>;

  const row = (skill: PluginReview["skills"][number]) => <div className="share-row" key={`${skill.kind}-${skill.name}`}>
    <span className="share-row-copy">
      <strong>{skill.kind === "command" ? `/${skill.name}` : skill.name}</strong>
      {skill.description && <span>{skill.description}</span>}
      {skill.otherFiles > 0 && <span>{t("sharing.plugins.otherFiles", { count: skill.otherFiles })}</span>}
      {skill.usesPluginFiles && <span className="share-attention">{t("sharing.plugins.usesFiles")}</span>}
      {skill.error && <span className="share-attention">{t("sharing.plugins.notAdded", { reason: skill.error })}</span>}
    </span>
    {!skill.error && <Switch className="mt-0.5" checked={on.has(skill.name)} label={t("sharing.plugins.turnOnNamed", { name: skill.name })} onChange={(event) => setOn(toggle(on, skill.name, event.target.checked))} />}
  </div>;

  return <ShareDialog title={t("sharing.plugins.reviewTitle", { name: plan.name })} back={() => openPlugins({ kind: "list" })} close={close} footer={<>
    <TargetPicker view={view} target={current.target} change={(next) => void retarget(next)} disabled={busy} />
    <button type="button" className="button" onClick={close}>{t("common.cancel")}</button>
    <button type="button" className="button primary" disabled={busy || (!usable.length && !servers.size)} onClick={() => void add()}>{busy ? t("sharing.adding") : t("sharing.plugins.add")}</button>
  </>}>
    {(plan.description || plan.version) && <p className="share-lede">{[plan.version && t("sharing.plugins.version", { version: plan.version }), plan.description].filter(Boolean).join(" ")}</p>}
    {plan.upgrade && <p className="share-lede">{plan.upgrade.fromVersion ? t("security.plugin.updateFrom", { version: plan.upgrade.fromVersion }) : t("security.plugin.updateFromEarlier")}</p>}
    {plan.upgrade && <PluginUpgradeChanges upgrade={plan.upgrade} />}
    {plan.skills.length > 0 && <section className="flex flex-col gap-1" aria-label={t("sharing.skills")}><h3>{t("sharing.count.skill", { count: plan.skills.length })}</h3><div className="share-list">{plan.skills.map(row)}</div></section>}
    {plan.commands.length > 0 && <section className="flex flex-col gap-1" aria-label={t("sharing.plugins.commands")}>
      <h3>{t("sharing.plugins.commandsHead", { count: plan.commands.length })}</h3><div className="share-list">{plan.commands.map(row)}</div>
    </section>}
    {!plan.skills.length && !plan.commands.length && <EmptyState>{t("sharing.plugins.empty")}</EmptyState>}
    {plan.servers.length > 0 && <section className="flex flex-col gap-1" aria-label={t("sharing.plugins.servers")}>
      <h3>{t("sharing.plugins.serversHead", { count: plan.servers.length })}</h3>
      <div className="share-list">{plan.servers.map((server) => <div className="share-row" key={server.name}>
        <span className="share-row-copy">
          <strong>{server.name}</strong>
          {server.capabilities ? <>
            {server.capabilities.command !== undefined && <span className="plugins-where" dir="ltr">{t("security.plugin.runs", { command: server.capabilities.command })}</span>}
            {server.capabilities.url !== undefined && <span className="plugins-where" dir="ltr">{t("security.plugin.connects", { url: server.capabilities.url })}</span>}
            {server.capabilities.env.length > 0 && <span>{t("security.plugin.env", { names: server.capabilities.env.join(", ") })}</span>}
            {server.capabilities.headers.length > 0 && <span>{t("security.plugin.headers", { names: server.capabilities.headers.join(", ") })}</span>}
          </> : server.where && <span className="plugins-where" dir="ltr">{server.where}</span>}
          {server.error && <span className="share-attention">{t("sharing.plugins.notAdded", { reason: server.error })}</span>}
        </span>
        {server.spec && <Switch className="mt-0.5" checked={servers.has(server.name)} label={t("sharing.plugins.addNamed", { name: server.name })} onChange={(event) => setServers(toggle(servers, server.name, event.target.checked))} />}
      </div>)}</div>
    </section>}
    {plan.notAdded.length > 0 && <section className="flex flex-col gap-1" aria-label={t("sharing.plugins.notAddedLabel")}>
      <h3>{t("sharing.plugins.notAddedHead")}</h3>
      <div className="share-list">{plan.notAdded.map((part) => <div className="share-row" key={part.kind}>
        <span className="share-row-copy"><strong>{t(part.kind === "agents" ? "sharing.plugins.agents" : "sharing.plugins.hooks")}</strong><span>{part.names.join(", ")}</span></span>
      </div>)}</div>
    </section>}
    {plan.leftOut > 0 && <p className="text-xs text-muted">{t("sharing.plugins.leftOut", { count: plan.leftOut })}</p>}
    <Problem text={problem} />
  </ShareDialog>;
}

/** One added plugin: its switches, where its skills go, and removal. */
function PluginInspector({ view, id, close }: { view: CrewView; id: string; close: () => void }) {
  const t = useT();
  const [list] = usePlugins(view);
  const [problem, setProblem] = useState("");
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const plugin = list?.find((entry) => entry.id === id);
  const run = async (action: () => Promise<unknown>) => {
    setBusy(true); setProblem("");
    try { await action(); } catch (error) { setProblem(messageOf(error)); } finally { setBusy(false); }
  };
  if (list && !plugin) return <ShareDialog title={t("sharing.plugins.plugin")} back={() => openPlugins({ kind: "list" })} close={close}><p className="text-xs text-muted">{t("sharing.plugins.gone")}</p></ShareDialog>;
  if (!plugin) return null;
  const anyOn = plugin.skills.some((skill) => skill.on);
  return <ShareDialog title={plugin.name} back={() => openPlugins({ kind: "list" })} close={close} footer={confirming ? <>
    <span className="me-auto text-xs text-muted">{t("sharing.plugins.removeLine")}</span>
    <Button onClick={() => setConfirming(false)}>{t("sharing.plugins.keep")}</Button>
    <Button variant="danger" disabled={busy} onClick={() => void run(async () => { await api.remove(plugin.id); openPlugins({ kind: "list" }); })}>{t("sharing.plugins.remove")}</Button>
  </> : <Button className="me-auto" onClick={() => setConfirming(true)}>{t("sharing.plugins.removeAction")}</Button>}>
    {plugin.description && <p className="share-lede">{plugin.description}</p>}
    <label className="plugins-master">
      <span className="share-row-copy"><strong>{t("sharing.plugins.use")}</strong><span>{plugin.target.kind === "app" ? t("sharing.plugins.goesEvery") : t("sharing.plugins.goesBot", { name: targetName(view, plugin.target) })}</span></span>
      <Switch label={t("sharing.plugins.use")} checked={plugin.enabled && anyOn} disabled={busy}
        onChange={(event) => void run(() => api.setEnabled(plugin.id, event.target.checked))} />
    </label>
    {!anyOn && <p className="text-xs text-muted">{t("sharing.plugins.allOff")}</p>}
    <section className="flex flex-col gap-1" aria-label={t("sharing.plugins.skills")}>
      <h3>{t("sharing.skills")} <span className="font-normal">{plugin.skills.length}</span></h3>
      <div className="share-list">{plugin.skills.map((skill) => <label className="share-row cursor-pointer" key={skill.name}>
        <span className="share-row-copy">
          <strong>{skill.kind === "command" ? `/${skill.name}` : skill.name}</strong>
          <span>{skill.kind === "command" ? t("sharing.plugins.personOnly") : skill.description}</span>
          {skill.problem && <span className="share-attention">{skill.problem}</span>}
        </span>
        <Switch label={t("sharing.plugins.skillOn", { name: skill.name })} checked={skill.on} disabled={busy}
          onChange={(event) => void run(() => api.setSkill(plugin.id, skill.name, event.target.checked))} />
      </label>)}</div>
    </section>
    {plugin.connectors.length > 0 && <p className="text-xs leading-5 text-muted">{t("sharing.plugins.connectors", { names: plugin.connectors.join(", ") })}</p>}
    {plugin.notAdded.length > 0 && <p className="text-xs leading-5 text-muted">{t("sharing.plugins.notAddedList", { list: plugin.notAdded.map((part) => t(part.kind === "agents" ? "sharing.plugins.agentCount" : "sharing.plugins.hookCount", { count: part.names.length })).join(", ") })}</p>}
    <Problem text={problem} />
  </ShareDialog>;
}

export function PluginsOverlay({ view }: { view: CrewView }) {
  const { page, dialog } = usePluginsScreen();
  // Back from a dialog returns to the page when it is open, else closes.
  const close = page ? closePluginDialog : () => openPlugins(null);
  return <>
    {page && <PluginsPage view={view} covered={!!dialog} />}
    {dialog?.kind === "inspect" && <PluginInspector key={dialog.id} view={view} id={dialog.id} close={close} />}
    {dialog?.kind === "review" && <PluginReviewDialog key={dialog.token} view={view} token={dialog.token} review={dialog.review} target={dialog.target} close={close} />}
  </>;
}
