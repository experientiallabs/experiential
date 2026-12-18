import { useCallback, useEffect, useState } from "react";
import type { ExportCardView, ShareApi } from "../../../../main/crew-features/share.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { messageOf } from "./ShareDialog.js";
import { openShare } from "./store.js";

const api = crewFeature<ShareApi>("share");
const MARKER = "crew-share-card ";
const statusText = { draft: "Not saved yet", saved: "Saved", published: "Published" } as const;

/** The card a token in a crew_share result points at, or null for other results (errors, imports). */
export function cardToken(output: string): string | null {
  if (!output.startsWith(MARKER)) return null;
  try {
    const value = JSON.parse(output.slice(MARKER.length, output.indexOf("\n") >= 0 ? output.indexOf("\n") : undefined)) as { token?: unknown };
    return typeof value.token === "string" ? value.token : null;
  } catch { return null; }
}

/** A Crew file a bot exported in chat: what it holds, where it went, and what to do with it next. */
export function ExportCard({ token }: { token: string }) {
  const [card, setCard] = useState<ExportCardView | null>(null);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const load = useCallback(() => void api.card(token).then(setCard, (error) => setProblem(messageOf(error))), [token]);
  useEffect(load, [load]);
  useCrewFeatureEvent("share", "card-changed", (payload) => { if ((payload as { token?: string })?.token === token) load(); });
  async function act(action: () => Promise<ExportCardView>) {
    setBusy(true); setProblem("");
    try { setCard(await action()); } catch (error) { setProblem(messageOf(error)); } finally { setBusy(false); }
  }
  if (!card) return <section className="crew-handoff share-card-chat" aria-label="Crew file">{problem ? <p className="text-xs text-danger">{problem}</p> : <p className="text-xs text-muted">Preparing the Crew file…</p>}</section>;
  const lead = card.channels[0]?.lead;
  const rows: [string, string][] = [
    ...(card.kind === "bot" ? [["Personality", card.bots[0]?.personality || "None"] as [string, string]] : []),
    ...(lead ? [["Team lead", lead] as [string, string], ["Teammates", card.channels[0]!.members.join(", ")] as [string, string]] : []),
    ...(card.kind === "team" && !lead ? [["Bots", card.bots.map((bot) => bot.name).join(", ")] as [string, string]] : []),
    ["Skills", [...new Set(card.bots.flatMap((bot) => bot.skills))].join(", ") || "None"],
    ["Connectors to connect", [...new Set(card.bots.flatMap((bot) => bot.connectors))].join(", ") || "None"],
  ];
  return <section className="crew-handoff share-card-chat" aria-label={`Crew file ${card.name}`}>
    <div className="flex items-baseline gap-2">
      <strong className="text-[13px]">{card.name}</strong>
      <span className="text-xs text-muted">{card.kind === "bot" ? "Bot" : card.kind === "channel" ? "Channel" : "Team"} · {statusText[card.status]}</span>
    </div>
    <dl className="share-details">
      {rows.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
    </dl>
    {card.removedSecrets > 0 && <p className="text-xs text-muted">{card.removedSecrets} credential-like value{card.removedSecrets === 1 ? " was" : "s were"} removed from the file. Remove {card.removedSecrets === 1 ? "it" : "them"} from the bot to publish.</p>}
    {card.savedPath && <p className="truncate text-xs text-muted" title={card.savedPath}>Saved to {card.savedPath}</p>}
    {card.published && <p className="text-xs text-muted">Published to {card.published.repo}
      {" · "}<button className="underline" onClick={() => void api.openPublished(token, "file")}>View on GitHub</button>
      {card.published.pullRequestUrl && <>{" · "}<button className="underline" onClick={() => void api.openPublished(token, "pull")}>View pull request</button></>}
      {" · "}<button className="underline" onClick={() => void window.desktop.copyText(card.published!.pullRequestUrl ?? card.published!.fileUrl)}>Copy link</button></p>}
    <div className="flex flex-wrap gap-2">
      <button className="button" disabled={busy} onClick={() => void act(() => api.cardSaveFile(token))}>Save file…</button>
      <button className="button" disabled={busy} onClick={() => void act(() => api.cardSaveTemplate(token))}>{card.templateId ? "Template saved" : "Save as template"}</button>
      <button className="button" disabled={busy} onClick={() => openShare({ kind: "publish", token })}>Publish to GitHub…</button>
      {(card.savedPath || card.templateId) && <>
        <button className="button" disabled={busy} onClick={() => void act(() => api.cardUpdate(token))}>Update</button>
        <button className="button" disabled={busy} onClick={() => void act(() => api.cardRemove(token))}>Delete</button>
      </>}
    </div>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}
