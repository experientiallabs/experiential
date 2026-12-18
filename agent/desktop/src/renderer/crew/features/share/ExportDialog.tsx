import { useEffect, useState } from "react";
import type { ExportSummary, ExportTarget, ShareApi } from "../../../../main/crew-features/share.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { BotAvatar } from "../../Avatar.js";
import { crewFeature } from "../../view.js";
import { messageOf, Problem, ShareDialog } from "./ShareDialog.js";
import { openShare } from "./store.js";

const api = crewFeature<ShareApi>("share");
const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? "" : "s"}`;

/** What an export holds, then Save file, Save as template or Copy. */
export function ExportDialog({ target: initial, close }: { target: ExportTarget; close: () => void }) {
  const modelName = useModelName();
  const [target, setTarget] = useState(initial);
  const [summary, setSummary] = useState<ExportSummary | null>(null);
  const [problem, setProblem] = useState("");
  const [done, setDone] = useState("");
  const [busy, setBusy] = useState(false);
  const [showText, setShowText] = useState<string | null>(null);
  const team = target.kind === "team";
  const [name, setName] = useState(team ? target.name ?? "My crew" : "");
  useEffect(() => {
    let current = true;
    void api.summary(target).then((value) => { if (current) { setSummary(value); setProblem(""); } }, (error) => { if (current) setProblem(messageOf(error)); });
    return () => { current = false; };
  }, [target]);

  async function act(action: () => Promise<string | null>) {
    setBusy(true); setProblem(""); setDone("");
    try { const result = await action(); if (result) setDone(result); }
    catch (error) { setProblem(messageOf(error)); }
    finally { setBusy(false); }
  }
  const title = summary ? `Export ${summary.name}` : "Export";
  const removed = summary?.removedSecrets ?? 0;
  return <ShareDialog title={title} close={close} footer={<>
    <button type="button" className="button mr-auto" disabled={!summary || busy} onClick={() => void act(async () => {
      const text = showText ?? await api.preview(target);
      setShowText(text);
      await window.desktop.copyText(text);
      return "Copied the Crew file.";
    })}>Copy</button>
    <button type="button" className="button" disabled={!summary || busy || removed > 0} title={removed ? "Remove the credential-like text before publishing" : undefined}
      onClick={() => openShare({ kind: "publish", target })}>Publish…</button>
    <button type="button" className="button" disabled={!summary || busy} onClick={() => void act(async () => {
      const card = await api.saveTemplate(target);
      return `Saved “${card.name}” to your templates.`;
    })}>Save as template</button>
    <button type="button" className="button primary" disabled={!summary || busy} onClick={() => void act(async () => {
      const saved = await api.saveFile(target);
      return saved ? `Saved to ${saved.path}` : null;
    })}>Save file…</button>
  </>}>
    {team && <label className="crew-field">Team name
      <input value={name} maxLength={60} onChange={(event) => setName(event.target.value)}
        onBlur={() => setTarget({ kind: "team", name: name.trim() || "My crew" })} onKeyDown={(event) => { if (event.key === "Enter") setTarget({ kind: "team", name: name.trim() || "My crew" }); }} />
    </label>}
    {summary && <section aria-label="Included">
      <h3>{summary.kind === "team" ? `${plural(summary.bots.length, "bot")}, ${plural(summary.channels.length, "channel")}` : summary.kind === "channel" ? `${summary.name} and its ${plural(summary.bots.length, "bot")}` : "Profile"}</h3>
      <div className="share-list">
        {summary.bots.map((bot) => <div className="share-row" key={bot.name}>
          <BotAvatar bot={bot} size={28} />
          <span className="share-row-copy"><strong>{bot.name}</strong>
            <span>{[bot.role, bot.model ? modelName(bot.model) : "", bot.skills.length ? plural(bot.skills.length, "skill") : ""].filter(Boolean).join(" · ")}</span>
            {bot.connectors.length > 0 && <span>Uses {bot.connectors.join(", ")} (the importer connects their own)</span>}
          </span>
        </div>)}
        {summary.channels.map((channel) => <div className="share-row" key={channel.name}>
          <span className="share-row-copy"><strong>#{channel.name}</strong><span>{channel.lead} leads {channel.members.join(", ")}</span></span>
        </div>)}
      </div>
    </section>}
    <p className="text-xs leading-5 text-muted">Never included: conversations, memory, files, pictures, keys, accounts and project folders.{removed ? ` ${plural(removed, "credential-like value")} will be removed.` : ""}</p>
    {showText !== null && <pre className="share-preview" aria-label="Crew file">{showText}</pre>}
    {done && <p role="status" className="text-xs text-accent">{done}{done.startsWith("Saved “") && <> <button type="button" className="underline" onClick={() => openShare({ kind: "gallery" })}>Open templates</button></>}</p>}
    <Problem text={problem} />
  </ShareDialog>;
}
