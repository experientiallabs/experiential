import { useEffect, useState } from "react";
import { ArrowUpRight, Hand } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import type { CrewView } from "../slots/types.js";
import { BrowserGate, LiveView } from "./LiveView.js";
import { useT } from "../locales/use-locale.js";
import { ProfileChooser, SignedInSitesList } from "./Profiles.js";
import { EmptyState, SettingsRow, Switch } from "../../ui/index.js";
import { browserApi, useBrowserOverlay, useBrowserOverview, usePanelTarget } from "./state.js";

/**
 * The user's own Chrome, through the app's browser access: the bot works in a colored tab group of
 * the user's Chrome, which the user shares tab by tab. Take control ends the bot's access for this chat.
 */
function YourChrome({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const [enabled, setEnabled] = useState<boolean | null>(null);
  const [problem, setProblem] = useState("");
  const [chats, setChats] = useState(view.state.browserChats);
  useEffect(() => { void window.desktop.browserAccess().then(setEnabled, () => setEnabled(false)); }, []);
  useEffect(() => window.desktop.onEvent((event) => { if (event.type === "browser-chats") setChats(event.chats); }), []);
  const connected = chats.includes(bot.conversationId);
  // The tabs it holds in your Chrome now, read again while connected (they change as tabs move in and out of its group).
  const [tabs, setTabs] = useState<{ site: string; title: string }[]>([]);
  useEffect(() => {
    if (!connected) { setTabs([]); return; }
    const read = () => void window.desktop.browserTabs(bot.conversationId).then(setTabs, () => setTabs([]));
    read();
    const timer = setInterval(read, 3000);
    return () => clearInterval(timer);
  }, [connected, bot.conversationId]);
  async function turn(on: boolean) {
    setProblem("");
    try { setEnabled(await window.desktop.browserAccess(on)); } catch (error) { setProblem((error as Error).message); }
  }
  if (enabled === null) return <p className="bb-note">{t("browser.loading")}</p>;
  return <section aria-label={t("browser.chrome.label")} className="bb-section">
    <div className="screen-kv"><span>{t("browser.chrome.extension")}</span><strong>{!enabled ? t("browser.chrome.off") : connected ? t("browser.chrome.working", { name: bot.name }) : t("browser.chrome.notConnected")}</strong></div>
    <div className="screen-actions">
      {!enabled && <button type="button" className="button sm" onClick={() => void turn(true)}>{t("browser.chrome.turnOn")}</button>}
      {enabled && connected && <button type="button" className="button sm" onClick={() => void window.desktop.takeBrowserControl(bot.conversationId).then(() => setChats((list) => list.filter((id) => id !== bot.conversationId)), (error: Error) => setProblem(error.message))}><Hand size={13} aria-hidden />{t("browser.takeControl")}</button>}
      {enabled && <button type="button" className="button sm" onClick={() => void window.desktop.openBrowserExtension().catch(() => setProblem(t("browser.chrome.storeFailed")))}>{t("browser.chrome.getExtension")}<ArrowUpRight size={13} aria-hidden /></button>}
    </div>
    {tabs.length > 0 && <ul className="bb-held-tabs" aria-label={t("browser.chrome.heldTabs", { name: bot.name })}>
      {tabs.map((tab, index) => <li key={index}><span className="min-w-0 flex-1 truncate">{tab.title || tab.site || t("browser.newTab")}</span>{tab.site && <span className="text-muted">{tab.site}</span>}</li>)}
    </ul>}
    <p className="screen-note">{connected ? t("browser.chrome.connectedNote") : t("browser.chrome.note", { name: bot.name })}</p>
    {problem && <p role="alert" className="bb-problem">{problem}</p>}
  </section>;
}

/** A bot's Browser tab: which browser it uses, the live page, and its sign-ins. */
export function BrowserTab({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const { overview, problem } = useBrowserOverview();
  const { target, state, reload } = usePanelTarget(bot.id, view.roster);
  // Shown at once; the roster catches up a moment later.
  const [chosen, setChosen] = useState<boolean | null>(null);
  useEffect(() => setChosen(null), [target?.enabled]);
  const overlay = useBrowserOverlay();
  if (!overview || !target) return <p className="bb-note">{problem || t("browser.loading")}</p>;
  const working = view.activity({ kind: "bot", id: bot.id }).working;
  const builtIn = target.profile !== "chrome";
  const elsewhere = overlay?.kind === "max" && overlay.botId === bot.id;
  const ready = builtIn && target.enabled && overview.engine.state === "ready";
  return <>
    {/* Plain settings rows (P11): the one switch, where it browses as a field (never a label with a chevron), then extensions. */}
    <section aria-label={t("browser.tab.setup")} className="bb-head">
      {builtIn && <SettingsRow title={t("browser.tab.give", { name: bot.name })}
        description={target.sharedWith.length > 0 ? t("browser.tab.sharedWith", { names: target.sharedWith.join(", ") }) : undefined}>
        <Switch label={t("browser.tab.give", { name: bot.name })} checked={chosen ?? target.enabled} disabled={!overview.settings.enabled} onChange={(event) => {
          const on = event.target.checked;
          setChosen(on);
          void browserApi.setBot(bot.id, { enabled: on }).then(reload, (error: Error) => { setChosen(null); view.report(error.message); });
        }} />
      </SettingsRow>}
      <SettingsRow title={t("browser.profile.where", { name: bot.name })}>
        <ProfileChooser bot={bot} target={target} overview={overview} locked={working ? t("browser.tab.locked") : null} report={view.report} changed={() => void reload()} />
      </SettingsRow>
      {builtIn && target.enabled && <SettingsRow title={t("browser.tab.recordSteps")} description={t("browser.tab.recordStepsLine")}>
        <Switch label={t("browser.tab.recordSteps")} checked={target.recordSteps}
          onChange={(event) => void browserApi.setBot(bot.id, { recordSteps: event.target.checked }).then(reload, (error: Error) => view.report(error.message))} />
      </SettingsRow>}
      {builtIn && target.enabled && <SettingsRow title={target.sharedWith.length > 0 ? t("browser.tab.extensionsShared") : t("browser.tab.extensions")}>
        <Switch label={t("browser.tab.extensions")} checked={target.extensions}
          onChange={(event) => void browserApi.setBot(bot.id, { extensions: event.target.checked }).then(reload, (error: Error) => view.report(error.message))} />
      </SettingsRow>}
    </section>
    {!builtIn ? <YourChrome bot={bot} view={view} /> : <BrowserGate bot={bot} target={target} overview={overview} report={view.report} switched>
      {elsewhere ? <EmptyState>{t("browser.tab.elsewhere")}</EmptyState>
        : <LiveView bot={bot} target={target} state={state} mode="panel" native={overview.settings.nativePages} report={view.report} />}
    </BrowserGate>}
    {/* Reading sign-ins needs the browser running: an asleep one stays asleep until "Open it again". */}
    {ready && state?.status === "running" && <section aria-label={t("browser.tab.signedIn")} className="bb-section">
      <h3>{t("browser.tab.signedIn")}</h3>
      <SignedInSitesList key={target.key} botId={bot.id} refresh={state?.tabs.map((tab) => tab.url).join(" ")} />
    </section>}
  </>;
}
