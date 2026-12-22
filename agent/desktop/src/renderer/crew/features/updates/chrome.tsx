import { useEffect, useState } from "react";
import type { CrewView } from "../../slots/types.js";
import { openSettings } from "../../../components/SettingsDialog.js";
import { Button, Dialog } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { act, onReleaseNotesRequest, problemOf, updates, useUpdateStatus } from "./api.js";
import { Notes, ReleaseNotes } from "./settings.js";

const SECTION = "crew-updates";

/** One 28px sidebar line while an update is on offer: "Update ready · Restart", or the version and View. */
export function UpdateRow({ view }: { view: CrewView }) {
  const t = useT();
  const status = useUpdateStatus();
  if (!status || (status.phase !== "ready" && status.phase !== "available")) return null;
  const ready = status.phase === "ready";
  const version = status.latest?.version ?? "";
  const action = ready ? (status.kind === "appimage" ? t("updates.sidebar.restart") : t("updates.sidebar.install")) : t("updates.sidebar.view");
  const run = () => ready ? void act(() => updates.install()).catch((error) => view.report(problemOf(error))) : openSettings(SECTION);
  return <section className="crew-updates-row" aria-label={t("updates.sidebar.label")}>
    <span aria-hidden="true" className="crew-updates-mark" />
    <button type="button" className="crew-updates-row-copy" onClick={() => openSettings(SECTION)}>{ready ? t("updates.sidebar.ready") : t("updates.sidebar.available", { version })}</button>
    <button type="button" className="crew-updates-row-action" onClick={run}>{action}</button>
  </section>;
}

/** A strip under the chat header when installing an update failed; in flow, so it covers nothing. */
export function InstallFailedBanner() {
  const t = useT();
  const status = useUpdateStatus();
  if (!status || status.phase !== "error" || status.problem?.stage !== "install") return null;
  return <div className="crew-updates-banner" role="alert">
    <span className="crew-updates-banner-copy"><strong>{t("updates.banner.failed")}</strong>{status.problem.detail && <span>{status.problem.detail}</span>}</span>
    <Button size="sm" onClick={() => void act(async () => { await updates.dismissProblem(); return updates.install(); }).catch(() => {})}>{t("updates.tryAgain")}</Button>
    <Button size="sm" variant="ghost" onClick={() => void act(() => updates.dismissProblem()).catch(() => {})}>{t("updates.dismiss")}</Button>
  </div>;
}

/** What's new in the running version: after an update, and from Settings, Updates. Opens with no focus ring on its button. */
export function WhatsNewDialog() {
  const t = useT();
  const status = useUpdateStatus();
  const notes = status?.whatsNew ?? null;
  if (!notes) return null;
  const close = () => void act(() => updates.dismissWhatsNew()).catch(() => {});
  return <Dialog key={notes.version} title={t("updates.whatsNew.title", { version: notes.version })} onClose={close} closeLabel={t("updates.dismiss")}
    footer={<Button variant="primary" onClick={close}>{t("updates.whatsNew.ok")}</Button>}>
    {notes.body.trim() ? <Notes release={notes} /> : <p className="crew-updates-muted">{t("updates.whatsNew.fallback")}</p>}
  </Dialog>;
}

/** Every release's notes, when the account menu's What's new asks for them. */
export function ReleaseNotesOverlay() {
  const status = useUpdateStatus();
  const [open, setOpen] = useState(false);
  useEffect(() => onReleaseNotesRequest(() => setOpen(true)), []);
  return open && status ? <ReleaseNotes status={status} onClose={() => setOpen(false)} /> : null;
}
