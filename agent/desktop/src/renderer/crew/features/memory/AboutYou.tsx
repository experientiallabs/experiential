import { useCallback, useState } from "react";
import { X } from "lucide-react";
import type { AboutOverview } from "../../../../main/crew-features/memory.js";
import { dayLabel, memoryApi, problemOf, useMemoryChanged, type MemoryOwner } from "./api.js";
import { MemoryEditor } from "./MemoryEditor.js";
import { WaitingProposals } from "./Proposals.js";

const PERSON: MemoryOwner = { kind: "person" };

/** Settings, About you: what every bot with memory knows about the user, and what bots learned. */
export function AboutYou() {
  const [data, setData] = useState<AboutOverview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const load = useCallback(() => void memoryApi.about().then(setData, (error) => setProblem(problemOf(error))), []);
  useMemoryChanged(PERSON, load);
  return <div className="memory-tab memory-about">
    <MemoryEditor owner={PERSON} path="ABOUT.md" title="About you" showTitle={false} placeholder="Your name, your work, how you like answers. Every bot with memory reads this." />
    <WaitingProposals filter={{ target: "about" }} />
    <section aria-label="Added by your bots">
      <h3>Added by your bots</h3>
      {data?.learned.length ? <ul className="memory-notes">
        {data.learned.map((entry) => <li key={entry.line} className="memory-note">
          <div className="min-w-0 flex-1">
            <p className="memory-note-text">{entry.text}</p>
            <p className="memory-meta">{dayLabel(entry.date)} · from {entry.by}</p>
          </div>
          <button type="button" className="memory-icon" aria-label={`Remove: ${entry.text}`} title="Remove"
            onClick={() => void memoryApi.forget(PERSON, "ABOUT.md", entry.line).catch((error) => setProblem(problemOf(error))).finally(load)}><X size={13} /></button>
        </li>)}
      </ul> : <p className="memory-empty">Nothing yet. When you tell a bot a standing preference, it lands here.</p>}
      {problem && <p role="alert" className="memory-problem">{problem}</p>}
    </section>
  </div>;
}
