import { useEffect, useState, type FormEvent } from "react";
import type { ExportCardView, ExportTarget, PublishRequestInput, ShareApi } from "../../../../main/crew-features/share.js";
import { useConnectors } from "../../../components/Connectors.js";
import { crewFeature } from "../../view.js";
import { messageOf, Problem, ShareDialog } from "./ShareDialog.js";
import { openConnectorSettings } from "./store.js";
import { useT } from "../../locales/use-locale.js";

const api = crewFeature<ShareApi>("share");
const REMEMBER = "crew-publish-repo";

/** Publish a Crew file to the user's own GitHub repository, through their GitHub connector. */
export function PublishDialog({ token, target, fileName, close }: { token?: string; target?: ExportTarget; fileName?: string; close: () => void }) {
  const t = useT();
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
    return <ShareDialog title={t("sharing.publish.done")} close={close} footer={<>
      <button type="button" className="button" onClick={() => void window.desktop.copyText(published.pullRequestUrl ?? published.fileUrl)}>{t("sharing.copyLink")}</button>
      {published.pullRequestUrl && <button type="button" className="button" onClick={() => void api.openPublished(done.token, "pull")}>{t("sharing.viewPull")}</button>}
      <button type="button" className="button primary" onClick={() => void api.openPublished(done.token, "file")}>{t("sharing.viewOnGithub")}</button>
    </>}>
      <p className="share-lede" role="status">{published.pullRequestUrl ? t("sharing.publish.opened", { repo: published.repo, branch: published.branch }) : t("sharing.publish.committed", { repo: published.repo, branch: published.branch })}</p>
    </ShareDialog>;
  }
  return <ShareDialog title={t("sharing.publish.title")} close={close} footer={<>
    <button type="button" className="button mr-auto" disabled={busy} onClick={() => void api.openUpload(request).catch((error) => setProblem(messageOf(error)))}>{t("sharing.publish.upload")}</button>
    <button type="button" className="button" onClick={close}>{t("common.cancel")}</button>
    <button type="submit" form="share-publish" className="button primary" disabled={busy || !connected || !request.repo.trim()}>{busy ? t("sharing.publish.busy") : t("sharing.publish.action")}</button>
  </>}>
    {!connected && <div className="share-row items-center">
      <span className="share-row-copy"><strong>{t("sharing.publish.notConnected")}</strong><span>{t("sharing.publish.notConnectedLine")}</span></span>
      <button type="button" className="button" onClick={() => openConnectorSettings()}>{t("sharing.publish.connect")}</button>
    </div>}
    <form id="share-publish" className="flex flex-col gap-3" onSubmit={(event) => void submit(event)}>
      <label className="crew-field">{t("sharing.publish.repo")}<input value={request.repo} required placeholder={t("sharing.publish.repoPlaceholder")} autoFocus onChange={(event) => set({ repo: event.target.value })} /></label>
      <div className="flex gap-3">
        <label className="crew-field min-w-0 flex-1">{t("sharing.publish.branch")}<input value={request.base} onChange={(event) => set({ base: event.target.value })} /></label>
        <label className="crew-field min-w-0 flex-[2]">{t("sharing.publish.file")}<input value={request.path} onChange={(event) => set({ path: event.target.value })} /></label>
      </div>
      <label className="share-check"><input type="checkbox" checked={request.pullRequest} onChange={(event) => set({ pullRequest: event.target.checked })} />
        <span>{t("sharing.publish.pull")}<span>{request.base ? t("sharing.publish.pullLine", { branch: request.base }) : t("sharing.publish.pullLineAny")}</span></span></label>
    </form>
    <Problem text={problem} />
  </ShareDialog>;
}
