import { useEffect, useRef, useState } from "react";
import { Button, Dialog, Segmented, Select } from "../../../ui/index.js";
import { currentLocale, useT } from "../../locales/use-locale.js";
import { useCrewView } from "../../view.js";
import { boardApi, problemText, shortDate } from "./state.js";

/** Characters a catch-up request may have, as the host caps it. */
const REQUEST_LIMIT = 18_000;

/**
 * "Catch up": what changed on the board since the person last looked, summarized by the helper model;
 * or, for one channel, a request built from the last day or week (board changes and the channel's own
 * lines) that the person edits and sends to start the lead's turn.
 */
export function CatchUpDialog({ close }: { close: () => void }) {
  const t = useT();
  const view = useCrewView();
  const closeButton = useRef<HTMLButtonElement>(null);
  const [state, setState] = useState<{ summary: string; changes: number; since: number } | { problem: string } | null>(null);
  const [channelId, setChannelId] = useState("");
  const [span, setSpan] = useState<"day" | "week">("day");
  const [request, setRequest] = useState<string | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    let current = true;
    void boardApi.catchUp().then((result) => { if (current) setState(result); }, (error) => { if (current) setState({ problem: problemText(error) }); });
    return () => { current = false; };
  }, []);
  // A channel and a span: the request to edit, read again when either changes.
  useEffect(() => {
    if (!channelId) { setRequest(null); return; }
    let current = true;
    setRequest(null); setProblem("");
    void boardApi.catchUpRequest(channelId, span).then((text) => { if (current) setRequest(text); }, (error) => { if (current) setProblem(problemText(error)); });
    return () => { current = false; };
  }, [channelId, span]);
  async function send() {
    if (!request?.trim()) return;
    const chat = { kind: "channel" as const, id: channelId };
    try { await window.desktop.crew.send(chat, request.trim()); view.select(chat); close(); }
    catch (error) { setProblem(problemText(error)); }
  }
  const channels = view.roster.channels;
  return <Dialog title={t("teams.board.catchUp")} onClose={close} className="board-catch-up" initialFocus={closeButton}
    footer={<>
      <Button ref={closeButton} onClick={close}>{t("crew.editor.close")}</Button>
      {channelId && <Button variant="primary" disabled={!request?.trim()} onClick={() => void send()}>{t("roster.catchUp.send")}</Button>}
    </>}>
    <div className="board-catch-up-body" aria-live="polite">
      {channels.length > 0 && <div className="flex flex-wrap items-center gap-2">
        <Select<string> label={t("roster.catchUp.channel")} value={channelId} onChange={setChannelId}
          options={[{ value: "", label: t("roster.catchUp.board") }, ...channels.map((channel) => ({ value: channel.id, label: `#${channel.name}` }))]} />
        {channelId && <Segmented<"day" | "week"> size="sm" label={t("roster.catchUp.span")} value={span} onChange={setSpan}
          options={[{ value: "day", label: t("roster.catchUp.day") }, { value: "week", label: t("roster.catchUp.week") }]} />}
      </div>}
      {problem && <p role="alert" className="text-danger">{problem}</p>}
      {channelId
        ? request === null ? <p className="text-muted">{t("teams.board.reading")}</p>
          : <textarea className="board-catch-up-request" aria-label={t("roster.catchUp.request")} rows={10} maxLength={REQUEST_LIMIT} value={request} onChange={(event) => setRequest(event.target.value)} />
        : state === null ? <p className="text-muted">{t("teams.board.reading")}</p>
        : "problem" in state ? <p role="alert" className="text-danger">{state.problem}</p>
        : <>
          <p className="board-meta-line">{state.since ? t("teams.board.since", { date: shortDate(state.since), time: new Date(state.since).toLocaleTimeString(currentLocale(), { hour: "numeric", minute: "2-digit" }) }) : t("teams.board.sinceStart")}{state.changes ? ` · ${t("teams.board.changes", { count: state.changes })}` : ""}</p>
          <p className="whitespace-pre-wrap leading-6">{state.summary}</p>
        </>}
    </div>
  </Dialog>;
}
