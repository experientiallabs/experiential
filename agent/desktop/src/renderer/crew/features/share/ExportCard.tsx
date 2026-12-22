import { useCallback, useEffect, useState } from "react";
import { Check, MoreHorizontal } from "lucide-react";
import { Button, Card, IconButton, Menu, type MenuEntry, useMenu } from "../../../ui/index.js";
import type { ExportCardView, ShareApi } from "../../../../main/crew-features/share.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { messageOf } from "./ShareDialog.js";
import { openShare } from "./store.js";
import { useT } from "../../locales/use-locale.js";

const api = crewFeature<ShareApi>("share");
const MARKER = "crew-share-card ";

/** The card a token in a crew_share result points at, or null for other results (errors, imports). */
export function cardToken(output: string): string | null {
  if (!output.startsWith(MARKER)) return null;
  try {
    const value = JSON.parse(output.slice(MARKER.length, output.indexOf("\n") >= 0 ? output.indexOf("\n") : undefined)) as { token?: unknown };
    return typeof value.token === "string" ? value.token : null;
  } catch { return null; }
}

/** A Crew file a bot exported in chat: what it holds, where it went, and what to do with it next. */
export function ExportCard({ token }: { token: string }) {
  const t = useT();
  const [card, setCard] = useState<ExportCardView | null>(null);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const more = useMenu();
  // GP-43: a failed load or action says so with Try again, which repeats it.
  const [retry, setRetry] = useState<(() => void) | null>(null);
  const load = useCallback(() => { setProblem(""); void api.card(token).then(setCard, (error) => { setProblem(messageOf(error)); setRetry(() => load); }); }, [token]);
  useEffect(load, [load]);
  useCrewFeatureEvent("share", "card-changed", (payload) => { if ((payload as { token?: string })?.token === token) load(); });
  async function act(action: () => Promise<ExportCardView>) {
    setBusy(true); setProblem(""); setRetry(null);
    try { setCard(await action()); } catch (error) { setProblem(messageOf(error)); setRetry(() => () => void act(action)); } finally { setBusy(false); }
  }
  const failure = problem ? <p role="alert" className="text-xs text-danger">{problem}{retry && <>{" "}<button type="button" className="ui-link" onClick={retry}>{t("sharing.card.tryAgain")}</button></>}</p> : null;
  if (!card) return <Card className="crew-handoff share-card-chat" aria-label={t("sharing.crewFile")}>{failure ?? <p className="text-xs text-muted">{t("sharing.card.preparing")}</p>}</Card>;
  const lead = card.channels[0]?.lead;
  const rows: [string, string][] = [
    ...(card.kind === "bot" ? [[t("sharing.card.personality"), card.bots[0]?.personality || t("sharing.card.none")] as [string, string]] : []),
    ...(lead ? [[t("sharing.card.lead"), lead] as [string, string], [t("sharing.card.teammates"), card.channels[0]!.members.join(", ")] as [string, string]] : []),
    ...(card.kind === "team" && !lead ? [[t("sharing.bots"), card.bots.map((bot) => bot.name).join(", ")] as [string, string]] : []),
    [t("sharing.skills"), [...new Set(card.bots.flatMap((bot) => bot.skills))].join(", ") || t("sharing.card.none")],
    [t("sharing.card.connectors"), [...new Set(card.bots.flatMap((bot) => bot.connectors))].join(", ") || t("sharing.card.none")],
  ];
  return <Card className="crew-handoff share-card-chat" aria-label={t("sharing.card.named", { name: card.name })}>
    <div className="flex items-baseline gap-2">
      <strong className="text-[13px] font-semibold">{card.name}</strong>
      <span className="text-xs text-muted">{t(`sharing.kind.${card.kind}`)} · {t(`sharing.card.status.${card.status}`)}</span>
    </div>
    <dl className="share-details">
      {rows.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
    </dl>
    {card.removedSecrets > 0 && <p className="text-xs text-muted">{t("sharing.card.removed", { count: card.removedSecrets })}</p>}
    {card.savedPath && <p className="truncate text-xs text-muted" title={card.savedPath}>{t("sharing.savedTo", { path: card.savedPath })}</p>}
    {card.published && <p className="text-xs text-muted">{t("sharing.card.publishedTo", { repo: card.published.repo })}
      {" · "}<button className="ui-link" onClick={() => void api.openPublished(token, "file")}>{t("sharing.viewOnGithub")}</button>
      {card.published.pullRequestUrl && <>{" · "}<button className="ui-link" onClick={() => void api.openPublished(token, "pull")}>{t("sharing.viewPull")}</button></>}
      {" · "}<button className="ui-link" onClick={() => void window.desktop.copyText(card.published!.pullRequestUrl ?? card.published!.fileUrl)}>{t("sharing.copyLink")}</button></p>}
    <div className="share-card-actions">
      <Button variant="primary" size="sm" disabled={busy} onClick={() => void act(() => api.cardSaveFile(token))}>{t("sharing.saveFile")}</Button>
      {card.templateId ? <span className="inline-flex items-center gap-1 text-xs text-muted"><Check size={13} aria-hidden="true" />{t("sharing.card.templateSaved")}</span>
        : <Button size="sm" variant="ghost" disabled={busy} onClick={() => void act(() => api.cardSaveTemplate(token))}>{t("sharing.saveTemplate")}</Button>}
      <Button size="sm" variant="ghost" disabled={busy} onClick={() => openShare({ kind: "publish", token })}>{t("sharing.card.publish")}</Button>
      {(card.savedPath || card.templateId) && <IconButton label={t("sharing.card.more")} icon={<MoreHorizontal size={15} />} disabled={busy} aria-haspopup="menu" onClick={(event) => more.toggle(event.currentTarget)} />}
    </div>
    {more.anchor && <Menu label={t("sharing.card.more")} anchor={more.anchor} close={more.close} align="end" entries={[
      { id: "update", label: t("sharing.card.update"), run: () => void act(() => api.cardUpdate(token)) },
      { kind: "separator", id: "sep" },
      { id: "delete", label: t("sharing.delete"), danger: true, run: () => void act(() => api.cardRemove(token)) },
    ] satisfies MenuEntry[]} />}
    {failure}
  </Card>;
}
