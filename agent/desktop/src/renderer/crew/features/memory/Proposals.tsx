import { useCallback, useEffect, useState } from "react";
import type { Proposal } from "../../../../main/crew-features/memory.js";
import { useCrewFeatureEvent } from "../../view.js";
import { memoryApi, problemOf, when } from "./api.js";
import { useT } from "../../locales/use-locale.js";

/** One waiting change: what it says, who proposed it, and Accept / Edit / Dismiss. */
export function ProposalRow({ proposal, done, compact }: { proposal: Proposal; done?: () => void; compact?: boolean }) {
  const t = useT();
  const [editing, setEditing] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  async function act(action: () => Promise<unknown>) {
    setBusy(true); setProblem(null);
    try { await action(); setEditing(null); done?.(); } catch (error) { setProblem(problemOf(error)); } finally { setBusy(false); }
  }
  const verb = t(proposal.action === "forget" ? "knowledge.memory.verb.forget" : proposal.line ? "knowledge.memory.verb.replace" : proposal.target === "about" ? "knowledge.memory.verb.about" : "knowledge.memory.verb.remember");
  return <div className="memory-proposal" data-compact={compact ? "" : undefined}>
    <p className="memory-meta">{[verb, t("knowledge.memory.from", { name: proposal.from }), when(proposal.at)].join(" · ")}</p>
    {editing === null ? <p className="memory-note-text">{proposal.text}</p>
      : <input className="memory-input w-full" autoFocus value={editing} aria-label={t("knowledge.memory.editProposed")} maxLength={1000}
        onChange={(event) => setEditing(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter") { event.preventDefault(); void act(() => memoryApi.acceptProposal(proposal.id, editing)); }
          if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setEditing(null); }
        }} />}
    {proposal.quote && <p className="memory-meta memory-quote">“{proposal.quote}”</p>}
    {proposal.reason && <p className="memory-meta">{proposal.reason}</p>}
    <div className="memory-actions">
      <button type="button" className="button memory-small memory-primary" disabled={busy} onClick={() => void act(() => memoryApi.acceptProposal(proposal.id, editing ?? undefined))}>{t(editing === null ? "knowledge.memory.accept" : "knowledge.memory.saveAccept")}</button>
      {proposal.action === "save" && editing === null && <button type="button" className="button memory-small" disabled={busy} onClick={() => setEditing(proposal.text)}>{t("common.edit")}</button>}
      <button type="button" className="button memory-small" disabled={busy} onClick={() => void act(() => memoryApi.dismissProposal(proposal.id))}>{t("knowledge.dismiss")}</button>
    </div>
    {problem && <p role="alert" className="memory-problem">{problem}</p>}
  </div>;
}

/** The changes waiting for the person in one place (a channel's team memory, or About you). */
export function WaitingProposals({ filter, title: given }: { filter: { target?: "team" | "about"; channelId?: string; botId?: string }; title?: string }) {
  const t = useT();
  const title = given ?? t("knowledge.memory.waiting");
  const [rows, setRows] = useState<Proposal[]>([]);
  const key = JSON.stringify(filter);
  const load = useCallback(() => void memoryApi.proposals(filter).then(setRows, () => setRows([])), [key]);
  useEffect(load, [load]);
  useCrewFeatureEvent("memory", "proposals", load);
  if (!rows.length) return null;
  return <section aria-label={title}>
    <h3>{title}</h3>
    <div className="memory-rows">{rows.map((row) => <ProposalRow key={row.id} proposal={row} done={load} />)}</div>
  </section>;
}
