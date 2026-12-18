import { useCallback, useEffect, useState } from "react";
import type { Proposal } from "../../../../main/crew-features/memory.js";
import { useCrewFeatureEvent } from "../../view.js";
import { ProposalRow } from "./Proposals.js";
import type { ToolView } from "../../../events.js";
import { memoryApi, problemOf, type MemoryOwner } from "./api.js";

/** A stored entry line as its fact alone: no date, until, author or pin. */
const factOf = (line: string): string => line.replace(/^- \d{4}-\d{2}-\d{2} · /, "").replace(/( · (until \d{4}-\d{2}-\d{2}|by [^·]{1,60}|pinned))+$/, "");
const MARKER = /\n\(change (bot|channel|person):([A-Za-z0-9-]+):([A-Za-z0-9-]+)\)$/;

/** What a memory_update result says, split for the card: the verb, the note and the change to undo. */
export function readResult(output: string): { label: string; text: string; change?: { owner: MemoryOwner; id: string } } {
  const marker = MARKER.exec(output);
  const body = (marker ? output.slice(0, marker.index) : output).split("\n")[0]!;
  const colon = body.indexOf(": ");
  const label = colon > 0 ? body.slice(0, colon) : body.replace(/[.;].*$/, "");
  const rest = colon > 0 ? body.slice(colon + 2) : "";
  const text = rest.split(" / ").map((line) => factOf(line)).join("; ");
  const owner: MemoryOwner | null = !marker ? null : marker[1] === "person" ? { kind: "person" } : { kind: marker[1] as "bot" | "channel", id: marker[2]! };
  return { label, text, ...(owner && marker ? { change: { owner, id: marker[3]! } } : {}) };
}

/** A quiet line in the transcript when a bot saves to or forgets from memory, with Undo. */
export function MemoryCard({ tool, running }: { tool: ToolView; running: boolean }) {
  const result = tool.done && !tool.error ? readResult(tool.output) : null;
  const [state, setState] = useState<"ready" | "undoing" | "undone" | "gone">("ready");
  const [problem, setProblem] = useState<string | null>(null);
  const change = result?.change;
  useEffect(() => {
    if (!change) return;
    void memoryApi.change(change.owner, change.id).then((row) => setState(!row || !row.undoable ? "gone" : row.undone ? "undone" : "ready"), () => setState("gone"));
  }, [change?.id]);
  async function undo() {
    if (!change) return;
    setState("undoing"); setProblem(null);
    try { await memoryApi.undo(change.owner, change.id); setState("undone"); }
    catch (error) { setProblem(problemOf(error)); setState("ready"); }
  }
  if (!tool.done) return <p className="memory-card" aria-label="Memory">{running ? "Saving to memory..." : "Memory change stopped."}</p>;
  if (tool.error) return <p className="memory-card" aria-label="Memory" data-error="">Couldn't change memory: {tool.output.replace(/^Error:\s*/, "")}</p>;
  return <div className="memory-card" aria-label="Memory">
    <span className="memory-card-label">{state === "undone" ? `Undone: ${result!.label.toLowerCase()}` : result!.label}</span>
    {result!.text && <span className="memory-card-text" title={result!.text}>{result!.text}</span>}
    {change && state !== "gone" && state !== "undone" && <button type="button" className="memory-link shrink-0" disabled={state === "undoing"} onClick={() => void undo()}>{state === "undoing" ? "Undoing..." : "Undo"}</button>}
    {problem && <span role="alert" className="memory-problem">{problem}</span>}
  </div>;
}

/** A bot's proposal to team memory in the transcript: Accept, Edit or Dismiss right there. */
export function ProposalCard({ tool, running }: { tool: ToolView; running: boolean }) {
  const id = tool.done && !tool.error ? /\(proposal ([A-Za-z0-9-]+)\)$/.exec(tool.output)?.[1] : undefined;
  const [proposal, setProposal] = useState<Proposal | null | undefined>(undefined);
  const load = useCallback(() => { if (id) void memoryApi.proposal(id).then(setProposal, () => setProposal(null)); }, [id]);
  useEffect(load, [load]);
  useCrewFeatureEvent("memory", "proposals", load);
  if (!tool.done) return <p className="memory-card" aria-label="Team memory proposal">{running ? "Proposing a team note..." : "Proposal stopped."}</p>;
  if (tool.error) return <p className="memory-card" aria-label="Team memory proposal" data-error="">Couldn't propose a team note: {tool.output.replace(/^Error:\s*/, "")}</p>;
  if (!proposal) return null;
  if (proposal.status !== "pending") return <div className="memory-card" aria-label="Team memory proposal">
    <span className="memory-card-label">{proposal.status === "accepted" ? "Saved to team memory" : "Dismissed"}</span>
    <span className="memory-card-text" title={proposal.text}>{proposal.text}</span>
  </div>;
  return <section className="memory-proposal-card" aria-label="Team memory proposal">
    <p className="memory-card-label">Team memory: waiting for you</p>
    <ProposalRow proposal={proposal} done={load} compact />
  </section>;
}
