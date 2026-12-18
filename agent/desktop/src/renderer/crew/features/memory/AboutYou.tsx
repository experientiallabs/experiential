import { useCallback, useState } from "react";
import { X } from "lucide-react";
import type { AboutOverview } from "../../../../main/crew-features/memory.js";
import { dayLabel, memoryApi, problemOf, useMemoryChanged, type MemoryOwner } from "./api.js";
import { MemoryEditor } from "./MemoryEditor.js";
import { WaitingProposals } from "./Proposals.js";
import { useT } from "../../locales/use-locale.js";
import { NoteText } from "./NoteText.js";

const PERSON: MemoryOwner = { kind: "person" };

/** Settings, About you: what every bot with memory knows about the user, and what bots learned. */
export function AboutYou() {
  const t = useT();
  const [data, setData] = useState<AboutOverview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const load = useCallback(() => void memoryApi.about().then(setData, (error) => setProblem(problemOf(error))), []);
  useMemoryChanged(PERSON, load);
  return <div className="memory-tab memory-about">
    <MemoryEditor owner={PERSON} path="ABOUT.md" title={t("knowledge.memory.about")} showTitle={false} placeholder={t("knowledge.memory.aboutPlaceholder")} />
    <WaitingProposals filter={{ target: "about" }} />
    <section aria-label={t("knowledge.memory.addedByBots")}>
      <h3>{t("knowledge.memory.addedByBots")}</h3>
      {data?.learned.length ? <ul className="memory-notes">
        {data.learned.map((entry) => <li key={entry.line} className="memory-note">
          <div className="min-w-0 flex-1">
            <NoteText text={entry.text} />
            <p className="memory-meta">{dayLabel(entry.date)} · {t("knowledge.memory.from", { name: entry.by ?? "" })}</p>
          </div>
          <button type="button" className="memory-icon" aria-label={t("knowledge.memory.removeEntry", { text: entry.text })} title={t("common.remove")}
            onClick={() => void memoryApi.forget(PERSON, "ABOUT.md", entry.line).catch((error) => setProblem(problemOf(error))).finally(load)}><X size={13} /></button>
        </li>)}
      </ul> : <p className="memory-empty">{t("knowledge.memory.aboutEmpty")}</p>}
      {problem && <p role="alert" className="memory-problem">{problem}</p>}
    </section>
  </div>;
}
