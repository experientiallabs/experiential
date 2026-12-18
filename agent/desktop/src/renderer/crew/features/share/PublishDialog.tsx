import { useEffect, useState, type FormEvent } from "react";
import type { ExportCardView, ExportTarget, PublishRequestInput, ShareApi } from "../../../../main/crew-features/share.js";
import { useConnectors } from "../../../components/Connectors.js";
import { crewFeature } from "../../view.js";
import { messageOf, Problem, ShareDialog } from "./ShareDialog.js";
import { openConnectorSettings } from "./store.js";

const api = crewFeature<ShareApi>("share");
const REMEMBER = "crew-publish-repo";

/** Publish a Crew file to the user's own GitHub repository, through their GitHub connector. */
export function PublishDialog({ token, target, fileName, close }: { token?: string; target?: ExportTarget; fileName?: string; close: () => void }) {
  const { rows } = useConnectors();
  const github = rows.find((row) => row.id === "github");
  const connected = !!github?.connectionId;
  const [request, setRequest] = useState<PublishRequestInput>(() => {
    let repo = "";
    try { repo = localStorage.getItem(REMEMBER) ?? ""; } catch { /* Storage can be unavailable. */ }
    return { repo, base: "main", path: `crews/${fileName ?? "crew.crew.md"}`, pullRequest: true };
  });
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [done, setDone] = useState<ExportCardView | null>(null);
  useEffect(() => {
    if (fileName) return;
    const named = token ? api.card(token) : target ? api.summary(target) : null;
    void named?.then((file) => setRequest((current) => ({ ...current, path: `crews/${file.fileName}` })), () => {});
  }, [token, target, fileName]);
  const set = (change: Partial<PublishRequestInput>) => setRequest((current) => ({ ...current, ...change }));
  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true); setProblem("");
    try {
      const card = await api.publish(token ?? target!, request);
      try { localStorage.setItem(REMEMBER, request.repo); } catch { /* Remembering is a convenience. */ }
      setDone(card);
    } catch (error) { setProblem(messageOf(error)); }
    finally { setBusy(false); }
  }
  if (done?.published) {
    const { published } = done;
    return <ShareDialog title="Published" close={close} footer={<>
      <button type="button" className="button" onClick={() => void window.desktop.copyText(published.pullRequestUrl ?? published.fileUrl)}>Copy link</button>
      {published.pullRequestUrl && <button type="button" className="button" onClick={() => void api.openPublished(done.token, "pull")}>View pull request</button>}
      <button type="button" className="button primary" onClick={() => void api.openPublished(done.token, "file")}>View on GitHub</button>
    </>}>
      <p className="share-lede" role="status">{published.pullRequestUrl ? `Opened a pull request in ${published.repo} from ${published.branch}.` : `Committed to ${published.branch} in ${published.repo}.`}</p>
    </ShareDialog>;
  }
  return <ShareDialog title="Publish to your GitHub repository" close={close} footer={<>
    <button type="button" className="button mr-auto" disabled={busy} onClick={() => void api.openUpload(request).catch((error) => setProblem(messageOf(error)))}>Upload by hand…</button>
    <button type="button" className="button" onClick={close}>Cancel</button>
    <button type="submit" form="share-publish" className="button primary" disabled={busy || !connected || !request.repo.trim()}>{busy ? "Publishing…" : "Publish"}</button>
  </>}>
    {!connected && <div className="share-row items-center">
      <span className="share-row-copy"><strong>GitHub is not connected</strong><span>Publishing writes with your GitHub connector, as you.</span></span>
      <button type="button" className="button" onClick={() => openConnectorSettings()}>Connect GitHub</button>
    </div>}
    <form id="share-publish" className="flex flex-col gap-3" onSubmit={(event) => void submit(event)}>
      <label className="crew-field">Repository<input value={request.repo} required placeholder="owner/name" autoFocus onChange={(event) => set({ repo: event.target.value })} /></label>
      <div className="flex gap-3">
        <label className="crew-field min-w-0 flex-1">Branch<input value={request.base} onChange={(event) => set({ base: event.target.value })} /></label>
        <label className="crew-field min-w-0 flex-[2]">File<input value={request.path} onChange={(event) => set({ path: event.target.value })} /></label>
      </div>
      <label className="share-check"><input type="checkbox" checked={request.pullRequest} onChange={(event) => set({ pullRequest: event.target.checked })} />
        <span>Open a pull request<span>Commits on a new branch; off commits straight to {request.base || "the branch"}.</span></span></label>
    </form>
    <Problem text={problem} />
  </ShareDialog>;
}
