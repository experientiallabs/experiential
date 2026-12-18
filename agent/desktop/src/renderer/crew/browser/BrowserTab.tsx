import { useEffect, useState } from "react";
import { ArrowUpRight, Hand } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import type { CrewView } from "../slots/types.js";

/**
 * A bot's Browser tab, on the app's browser access: the bot works in a colored tab group of the
 * user's own Chrome, which the user shares tab by tab. Take control ends the bot's access for this
 * chat; the user keeps the tabs.
 */
export function BrowserTab({ bot, view }: { bot: CrewBot; view: CrewView }) {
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
  if (enabled === null) return <p className="text-xs text-muted">Loading...</p>;
  return <>
    <section aria-label="Browser">
      <h3>Browser</h3>
      <div className="screen-kv"><span>Where {bot.name} browses</span><strong>Your Chrome</strong></div>
      <div className="screen-kv"><span>This chat</span><strong>{!enabled ? "Browser access is off" : connected ? `Working in the "${bot.name}" tab group` : "Not connected"}</strong></div>
      <div className="screen-actions">
        {!enabled && <button type="button" className="button" onClick={() => void turn(true)}>Turn on browser access</button>}
        {enabled && connected && <button type="button" className="button" onClick={() => void window.desktop.takeBrowserControl(bot.conversationId).then(() => setChats((list) => list.filter((id) => id !== bot.conversationId)), (error: Error) => setProblem(error.message))}><Hand size={13} aria-hidden />Take control</button>}
        {enabled && <button type="button" className="button" onClick={() => void window.desktop.openBrowserExtension().catch(() => setProblem("Could not open the Chrome Web Store."))}>Get the Chrome extension<ArrowUpRight size={13} aria-hidden /></button>}
      </div>
      <p className="screen-note">{connected ? "Take control ends this chat's access; your tabs stay open." : `When ${bot.name} needs the web, Chrome asks which tabs to share with this chat.`}</p>
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    </section>
  </>;
}
