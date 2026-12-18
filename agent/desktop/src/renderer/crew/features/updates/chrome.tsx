import { useEffect, useRef } from "react";
import type { CrewView } from "../../slots/types.js";
import { openSettings } from "../../../components/SettingsDialog.js";
import { useT } from "../../locales/use-locale.js";
import { act, problemOf, updates, useUpdateStatus } from "./api.js";
import { Notes } from "./settings.js";

const SECTION = "crew-updates";

/** One sidebar line while an update is on offer: "Update ready · Restart", or the version and View. */
export function UpdateRow({ view }: { view: CrewView }) {
  const t = useT();
  const status = useUpdateStatus();
  if (!status || (status.phase !== "ready" && status.phase !== "available")) return null;
  const ready = status.phase === "ready";
  const version = status.latest?.version ?? "";
  const action = ready ? (status.kind === "appimage" ? t("updates.sidebar.restart") : t("updates.sidebar.install")) : t("updates.sidebar.view");
  const run = () => ready ? void act(() => updates.install()).catch((error) => view.report(problemOf(error))) : openSettings(SECTION);
  return <section className="crew-updates-row" aria-label={t("updates.sidebar.label")}>
    <button type="button" className="crew-updates-row-copy" onClick={() => openSettings(SECTION)}>{ready ? t("updates.sidebar.ready") : t("updates.sidebar.available", { version })}</button>
    <span aria-hidden="true" className="crew-updates-dot">·</span>
    <button type="button" className="crew-updates-row-action" onClick={run}>{action}</button>
  </section>;
}

/** A strip at the bottom of the window when installing an update failed. */
export function InstallFailedBanner() {
  const t = useT();
  const status = useUpdateStatus();
  if (!status || status.phase !== "error" || status.problem?.stage !== "install") return null;
  return <div className="crew-updates-banner" role="alert">
    <span className="crew-updates-banner-copy"><strong>{t("updates.banner.failed")}</strong>{status.problem.detail && <span>{status.problem.detail}</span>}</span>
    <button type="button" className="button" onClick={() => void act(async () => { await updates.dismissProblem(); return updates.install(); }).catch(() => {})}>{t("updates.tryAgain")}</button>
    <button type="button" className="button" onClick={() => void act(() => updates.dismissProblem()).catch(() => {})}>{t("updates.dismiss")}</button>
  </div>;
}

/** What's new in the running version: after an update, and from Settings, Updates. */
export function WhatsNewDialog() {
  const t = useT();
  const status = useUpdateStatus();
  const dialog = useRef<HTMLDialogElement>(null);
  const notes = status?.whatsNew ?? null;
  useEffect(() => {
    const node = dialog.current;
    if (notes && node && !node.open) node.showModal();
  }, [notes]);
  if (!notes) return null;
  const close = () => { dialog.current?.close(); void act(() => updates.dismissWhatsNew()).catch(() => {}); };
  return <dialog ref={dialog} className="crew-dialog crew-updates-whatsnew" aria-labelledby="crew-updates-whatsnew-title" onCancel={(event) => { event.preventDefault(); close(); }}>
    <form method="dialog" onSubmit={(event) => { event.preventDefault(); close(); }}>
      <header><h2 id="crew-updates-whatsnew-title">{t("updates.whatsNew.title", { version: notes.version })}</h2></header>
      <div className="crew-updates-whatsnew-body">
        {notes.body.trim() ? <Notes release={notes} /> : <p>{t("updates.whatsNew.fallback")}</p>}
      </div>
      <footer><button type="submit" className="button primary crew-updates-primary" autoFocus>{t("updates.whatsNew.ok")}</button></footer>
    </form>
  </dialog>;
}
