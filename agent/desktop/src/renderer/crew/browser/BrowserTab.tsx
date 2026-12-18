import { useEffect, useState } from "react";
import { ArrowUpRight, Hand } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import type { CrewView } from "../slots/types.js";
import { BrowserGate, LiveView } from "./LiveView.js";
import { ManageProfiles, ProfileChooser, SignedInSitesList } from "./Profiles.js";
import { browserApi, useBrowserOverlay, useBrowserOverview, usePanelTarget } from "./state.js";

/**
 * The user's own Chrome, through the app's browser access: the bot works in a colored tab group of
 * the user's Chrome, which the user shares tab by tab. Take control ends the bot's access for this chat.
 */
function YourChrome({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const [enabled, setEnabled] = useState<boolean | null>(null);
  const [problem, setProblem] = useState("");
  const [chats, setChats] = useState(view.state.browserChats);
  useEffect(() => { void window.desktop.browserAccess().then(setEnabled, () => setEnabled(false)); }, []);
  useEffect(() => window.desktop.onEvent((event) => { if (event.type === "browser-chats") setChats(event.chats); }), []);
  const connected = chats.includes(bot.conversationId);
  async function turn(on: boolean) {
    setProblem("");
    try { setEnabled(await window.desktop.browserAccess(on)); } catch (error) { setProblem((error as Error).message); }
  }
  if (enabled === null) return <p className="bb-note">Loading...</p>;
  return <section aria-label="Your Chrome" className="bb-section">
    <div className="screen-kv"><span>Extension</span><strong>{!enabled ? "Browser access is off" : connected ? `Working in the "${bot.name}" tab group` : "Not connected"}</strong></div>
    <div className="screen-actions">
      {!enabled && <button type="button" className="button" onClick={() => void turn(true)}>Turn on browser access</button>}
      {enabled && connected && <button type="button" className="button" onClick={() => void window.desktop.takeBrowserControl(bot.conversationId).then(() => setChats((list) => list.filter((id) => id !== bot.conversationId)), (error: Error) => setProblem(error.message))}><Hand size={13} aria-hidden />Take control</button>}
      {enabled && <button type="button" className="button" onClick={() => void window.desktop.openBrowserExtension().catch(() => setProblem("Could not open the Chrome Web Store."))}>Get the Chrome extension<ArrowUpRight size={13} aria-hidden /></button>}
    </div>
    <p className="screen-note">{connected ? "Take control ends this chat's access; your tabs stay open." : `When ${bot.name} needs the web, Chrome asks which tabs to share with this chat.`}</p>
    {problem && <p role="alert" className="bb-problem">{problem}</p>}
  </section>;
}

/** A bot's Browser tab: which browser it uses, the live page, and its sign-ins. */
export function BrowserTab({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const { overview, problem } = useBrowserOverview();
  const { target, state, reload } = usePanelTarget(bot.id, view.roster);
  // Shown at once; the roster catches up a moment later.
  const [chosen, setChosen] = useState<boolean | null>(null);
  useEffect(() => setChosen(null), [target?.enabled]);
  const overlay = useBrowserOverlay();
  if (!overview || !target) return <p className="bb-note">{problem || "Loading..."}</p>;
  const working = view.activity({ kind: "bot", id: bot.id }).working;
  const builtIn = target.profile !== "chrome";
  const elsewhere = overlay?.kind === "max" && overlay.botId === bot.id;
  const ready = builtIn && target.enabled && overview.engine.state === "ready";
  return <>
    <section aria-label="Browser setup" className="bb-head">
      <ProfileChooser bot={bot} target={target} overview={overview} locked={working ? "Stop this bot's turn before switching browser profiles." : null} report={view.report} changed={() => void reload()} />
      {builtIn && <input type="checkbox" role="switch" className="browser-access-switch" aria-label={`Give ${bot.name} a built-in browser`} title={target.enabled ? `${bot.name} can use its browser` : `Give ${bot.name} a built-in browser`}
        checked={chosen ?? target.enabled} disabled={!overview.settings.enabled} onChange={(event) => {
          const on = event.target.checked;
          setChosen(on);
          void browserApi.setBot(bot.id, { enabled: on }).then(reload, (error: Error) => { setChosen(null); view.report(error.message); });
        }} />}
    </section>
    {target.sharedWith.length > 0 && builtIn && <p className="bb-note">Shared with {target.sharedWith.join(", ")}.</p>}
    {builtIn && target.enabled && <label className="bb-note flex items-center justify-between gap-3">
      <span>Run browser extensions{target.sharedWith.length > 0 ? " (when every bot sharing it allows them)" : ""}</span>
      <input type="checkbox" role="switch" className="browser-access-switch" checked={target.extensions}
        onChange={(event) => void browserApi.setBot(bot.id, { extensions: event.target.checked }).then(reload, (error: Error) => view.report(error.message))} />
    </label>}
    {!builtIn ? <YourChrome bot={bot} view={view} /> : <BrowserGate bot={bot} target={target} overview={overview} report={view.report}>
      {elsewhere ? <div className="bb-empty"><strong>Showing in the full window</strong></div>
        : <LiveView bot={bot} target={target} state={state} mode="panel" native={overview.settings.nativePages} report={view.report} />}
    </BrowserGate>}
    {ready && <section aria-label="Signed-in sites" className="bb-section">
      <h3>Signed-in sites</h3>
      <SignedInSitesList key={target.key} botId={bot.id} refresh={state?.tabs.map((tab) => tab.url).join(" ")} />
    </section>}
    {builtIn && <details className="bb-details bb-section">
      <summary>Manage profiles</summary>
      <ManageProfiles overview={overview} report={view.report} />
    </details>}
  </>;
}
