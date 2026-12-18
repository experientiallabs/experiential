import { useState, type FormEvent } from "react";
import { ChevronRight, FileText, Folder, LayoutGrid } from "lucide-react";
import type { ImportCandidate, ImportSource, ShareApi } from "../../../../main/crew-features/share.js";
import { crewFeature } from "../../view.js";
import { messageOf, Problem, ShareDialog } from "./ShareDialog.js";
import { openShare } from "./store.js";

const api = crewFeature<ShareApi>("share");
const kindLabel = { bot: "Bot", channel: "Channel", team: "Team" } as const;

/** Where to import from: a Crew file, a folder of them, or a public GitHub link. Several files: pick one. */
export function ImportDialog({ found: initial, close }: { found?: ImportCandidate[]; close: () => void }) {
  const [link, setLink] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [problem, setProblem] = useState("");
  const [found, setFound] = useState<ImportCandidate[] | null>(initial ?? null);
  async function read(source: ImportSource, label: string) {
    setBusy(label); setProblem("");
    try {
      const candidates = await api.open(source);
      if (candidates.length === 1) openShare({ kind: "review", token: candidates[0]!.token, from: "import" });
      else if (candidates.length) setFound(candidates);
    } catch (error) { setProblem(messageOf(error)); }
    finally { setBusy(null); }
  }
  function submit(event: FormEvent) {
    event.preventDefault();
    if (link.trim()) void read({ type: "github", url: link.trim() }, "github");
  }
  if (found) {
    return <ShareDialog title="Choose a Crew file" close={close} back={() => setFound(null)}>
      <div className="share-list" role="list">
        {found.map((candidate) => <button type="button" role="listitem" key={candidate.token} className="share-source"
          onClick={() => openShare({ kind: "review", token: candidate.token, from: "import" })}>
          <span className="share-row-copy"><strong>{candidate.name}</strong>
            <span>{[kindLabel[candidate.kind], candidate.label, candidate.description].filter(Boolean).join(" · ")}</span></span>
          <ChevronRight size={15} />
        </button>)}
      </div>
    </ShareDialog>;
  }
  return <ShareDialog title="Import" close={close}>
    <div className="flex flex-col gap-1">
      <button type="button" className="share-source" disabled={busy !== null} onClick={() => void read({ type: "file" }, "file")}>
        <FileText size={16} /><span className="share-row-copy"><strong>Crew file…</strong><span>A .crew.md file from your computer</span></span>
      </button>
      <button type="button" className="share-source" disabled={busy !== null} onClick={() => void read({ type: "folder" }, "folder")}>
        <Folder size={16} /><span className="share-row-copy"><strong>Folder…</strong><span>Pick from the Crew files in a folder</span></span>
      </button>
      <button type="button" className="share-source" disabled={busy !== null} onClick={() => openShare({ kind: "gallery" })}>
        <LayoutGrid size={16} /><span className="share-row-copy"><strong>Templates</strong><span>Ready-made teams and bots</span></span>
      </button>
    </div>
    <form className="flex flex-col gap-2" onSubmit={submit}>
      <h3><label htmlFor="share-github-link">From a public GitHub link</label></h3>
      <div className="share-link">
        <input id="share-github-link" type="url" inputMode="url" placeholder="https://github.com/owner/repo/blob/main/team.crew.md" value={link} onChange={(event) => setLink(event.target.value)} />
        <button type="submit" className="button" disabled={!link.trim() || busy !== null}>{busy === "github" ? "Reading…" : "Read"}</button>
      </div>
    </form>
    <Problem text={problem} />
  </ShareDialog>;
}
