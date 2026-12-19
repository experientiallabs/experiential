import { useState, type FormEvent } from "react";
import { ChevronRight, FileText, Folder, LayoutGrid } from "lucide-react";
import type { ImportCandidate, ImportSource, ShareApi } from "../../../../main/crew-features/share.js";
import { crewFeature } from "../../view.js";
import { messageOf, Problem, ShareDialog } from "./ShareDialog.js";
import { openShare } from "./store.js";
import { useT } from "../../locales/use-locale.js";

const api = crewFeature<ShareApi>("share");

/** Where to import from: a Crew file, a folder of them, or a public GitHub link. Several files: pick one. */
export function ImportDialog({ found: initial, close }: { found?: ImportCandidate[]; close: () => void }) {
  const t = useT();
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
    return <ShareDialog title={t("sharing.import.choose")} close={close} back={() => setFound(null)}>
      <div className="share-list" role="list">
        {found.map((candidate) => <button type="button" role="listitem" key={candidate.token} className="share-source"
          onClick={() => openShare({ kind: "review", token: candidate.token, from: "import" })}>
          <span className="share-row-copy"><strong>{candidate.name}</strong>
            <span>{[t(`sharing.kind.${candidate.kind}`), candidate.label, candidate.description].filter(Boolean).join(" · ")}</span></span>
          <ChevronRight size={15} />
        </button>)}
      </div>
    </ShareDialog>;
  }
  return <ShareDialog title={t("sharing.import.title")} close={close}>
    <div className="flex flex-col gap-1">
      <button type="button" className="share-source" disabled={busy !== null} onClick={() => void read({ type: "file" }, "file")}>
        <FileText size={16} /><span className="share-row-copy"><strong>{t("sharing.import.file")}</strong><span>{t("sharing.import.fileLine")}</span></span>
      </button>
      <button type="button" className="share-source" disabled={busy !== null} onClick={() => void read({ type: "folder" }, "folder")}>
        <Folder size={16} /><span className="share-row-copy"><strong>{t("sharing.import.folder")}</strong><span>{t("sharing.import.folderLine")}</span></span>
      </button>
      <button type="button" className="share-source" disabled={busy !== null} onClick={() => openShare({ kind: "gallery" })}>
        <LayoutGrid size={16} /><span className="share-row-copy"><strong>{t("sharing.templates")}</strong><span>{t("sharing.import.templatesLine")}</span></span>
      </button>
    </div>
    <form className="flex flex-col gap-2" onSubmit={submit}>
      <h3><label htmlFor="share-github-link">{t("sharing.import.github")}</label></h3>
      <div className="share-link">
        <input id="share-github-link" type="url" inputMode="url" placeholder={t("sharing.import.githubPlaceholder")} value={link} onChange={(event) => setLink(event.target.value)} />
        <button type="submit" className="button" disabled={!link.trim() || busy !== null}>{busy === "github" ? t("sharing.reading") : t("sharing.import.open")}</button>
      </div>
    </form>
    <Problem text={problem} />
  </ShareDialog>;
}
