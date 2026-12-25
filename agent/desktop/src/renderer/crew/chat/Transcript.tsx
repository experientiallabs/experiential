import { Fragment, useEffect, useImperativeHandle, useLayoutEffect, useRef, useState, type ReactNode, type Ref } from "react";
import { ArrowDown, Copy, X, Download, FileCode, GitFork, Hash, Pin, PinOff, RefreshCw, SquarePen } from "lucide-react";
import { messageKey, siblings } from "../../../crew-chat-branches.js";
import type { ConversationMeta } from "../../../crew-chat-types.js";
import { crewAgentName, type CrewBot, type CrewChat, type Turn } from "../../../shared.js";
import { mentionPattern } from "../composer/mentions.js";
import { BotMessage } from "./BotMessage.js";
import { MessageBoundary } from "./MessageBoundary.js";
import { narration } from "./activity/steps.js";
import { citationsOf, dayLabel, promptOf, replySegments, replyText, sameDay, turnTime, type ReplySegment } from "./message-model.js";
import { UserMessage } from "./UserMessage.js";
import { chatApi, problemText } from "./useConversation.js";
import { requestChat } from "./commands-bus.js";
import { timelineSources, turnDecorations } from "../slots/turns.js";
import { promptRenderers } from "../slots/prompts.js";
import { messageFooters } from "../slots/messages.js";
import { emptyStates } from "../slots/empty.js";
import { messageMenuEntries } from "../slots/message-menu.js";
import { useTranscriptVersion } from "../slots/refresh.js";
import type { MessageMenuProps } from "../slots/types.js";
import { useCrewView } from "../view.js";
import { useCrewShell } from "../shell.js";
import { useT } from "../locales/use-locale.js";
import { Button, IconButton, type MenuEntry } from "../../ui/index.js";

/** How many runs draw at first; earlier ones load when the reader scrolls to the top. */
const WINDOW = 60;
/** Within this many pixels of the end, the transcript follows new output. */
const FOLLOW_SLACK = 24;

export interface TranscriptHandle {
  /** Opens the editor on the last message the user typed (↑ in an empty message box). */
  editLast(): boolean;
  scrollToEnd(): void;
  /** Scrolls to a message and flashes it. */
  reveal(key: string): void;
  /** Scrolls to the message a quoted passage came from and flashes it. */
  revealQuote(quote: string): void;
}

export interface TranscriptProps {
  ref?: Ref<TranscriptHandle>;
  chat: CrewChat;
  conversationId: string;
  turns: Turn[];
  path: string[];
  meta: ConversationMeta;
  speakerOf(runId: string): CrewBot | undefined;
  activeRunId: string | null;
  /** The conversation is running, starting or waiting for a run slot. */
  busy: boolean;
  showAll: boolean;
  /** A run the user has not seen yet starts after this one (captured when the chat opened). */
  seenBefore: string | null;
  reply(quote: string): void;
  openFile(path: string): void;
  openFork(fork: { conversationId: string; title: string }): void;
  report(problem: string): void;
  /** A reaction "yes" on a reply that waits for approval approves it. */
  approveByReaction?(runId: string): boolean;
  renderActivity(turn: Turn, running: boolean): ReactNode;
  renderCards(turn: Turn, running: boolean): ReactNode;
  renderEnding(turn: Turn, latest: boolean, laterMessages: boolean): ReactNode;
  /** Actions on the turn itself (Put files back, Redo this step), drawn in the reply's one action row; null for none. */
  renderTurnActions?(turn: Turn): ReactNode;
  markdown(text: string, streaming: boolean): ReactNode;
  empty: ReactNode;
  after?: ReactNode;
  /** A fork beside the chat: no edits, regenerations or forks (its runs are shared with the chat's). */
  limited?: boolean;
}

/** The reply as drawn: progress messages fold into the activity unless the user steered mid-turn. */
function segmentsOf(turn: Turn): ReplySegment[] {
  if (turn.events.some((event) => event.type === "user_message")) return replySegments(turn.events);
  const reply = narration(turn.events).reply;
  return reply.trim() ? [{ kind: "text", text: reply }] : [];
}

export function Transcript(props: TranscriptProps) {
  const { chat, conversationId, turns, path, meta, busy, report } = props;
  const t = useT();
  const crew = useCrewView();
  const shell = useCrewShell();
  useTranscriptVersion();
  const scroller = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const [atEnd, setAtEnd] = useState(true);
  const [limit, setLimit] = useState(WINDOW);
  const [editing, setEditing] = useState<string | null>(null);
  const [raw, setRaw] = useState<ReadonlySet<string>>(new Set());
  const runs = turns.map((turn) => turn.id);
  const byId = new Map(turns.map((turn) => [turn.id, turn]));
  const onScreen = path.flatMap((id) => byId.get(id) ?? []);
  const shown = props.showAll ? onScreen : onScreen.slice(-limit);
  const hiddenCount = onScreen.length - shown.length;

  useEffect(() => { setLimit(WINDOW); setEditing(null); follow.current = true; setAtEnd(true); }, [conversationId]);
  // A reply right after the same bot's reply, with no message of the person's between (a goal's next turn,
  // a channel member woken again), joins it: no second avatar or head. Whether a prompt shows is up to the
  // features that draw prompts, so the joining is read from what was drawn.
  useLayoutEffect(() => { joinConsecutive(scroller.current); });
  useLayoutEffect(() => {
    const element = scroller.current;
    if (element && follow.current) element.scrollTop = element.scrollHeight;
  });
  const scrollToEnd = () => {
    const element = scroller.current;
    follow.current = true; setAtEnd(true);
    element?.scrollTo({ top: element.scrollHeight, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  };
  const lastUser = [...shown].reverse().find((turn) => promptOf(turn).text.trim());
  useImperativeHandle(props.ref, () => ({
    editLast: () => {
      if (busy || props.limited || !lastUser || promptOf(lastUser).attachments.length) return false;
      setEditing(lastUser.id);
      return true;
    },
    scrollToEnd,
    reveal: (key) => reveal(key),
    revealQuote: (quote) => revealQuote(quote),
  }));
  /** The newest message (other than `except`'s turn) holding the passage's first line, flashed; else a note. */
  function revealQuote(quote: string, except?: string) {
    const line = quote.split("\n")[0]!.slice(0, 80);
    const source = [...shown].reverse().find((entry) => entry.id !== except && (replyText(entry.events).includes(line) || citationsOf(promptOf(entry).text).body.includes(line)));
    if (source) reveal(messageKey(source.id, replyText(source.events).includes(line) ? "bot" : "user"));
    else report(t("chatui.transcript.sourceGone"));
  }
  function reveal(key: string) {
    const [runId] = key.split(":");
    if (runId && !shown.some((turn) => turn.id === runId)) setLimit(Infinity);
    requestAnimationFrame(() => {
      const element = scroller.current?.querySelector<HTMLElement>(`[data-message="${CSS.escape(key)}"]`);
      if (!element) return;
      follow.current = false;
      element.scrollIntoView({ block: "center" });
      element.dataset.flash = "";
      setTimeout(() => { delete element.dataset.flash; }, 1200);
    });
  }

  // Reaching the top loads the next window of earlier messages, keeping the reader's place.
  const top = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const element = top.current;
    if (!element || !hiddenCount) return;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry?.isIntersecting || !scroller.current) return;
      const before = scroller.current.scrollHeight - scroller.current.scrollTop;
      setLimit((current) => current + WINDOW);
      requestAnimationFrame(() => { if (scroller.current) scroller.current.scrollTop = scroller.current.scrollHeight - before; });
    }, { root: scroller.current });
    observer.observe(element);
    return () => observer.disconnect();
  }, [hiddenCount]);

  const act = (action: () => Promise<unknown>) => void action().catch((error) => report(problemText(error)));
  const copy = (text: string) => window.desktop.copyText(text);

  /**
   * Versions of a message. Under the user's message: each different text it was edited to. Under the
   * reply: each answer to this same text (regenerations and retries).
   */
  function versionsOf(runId: string, side: "user" | "bot") {
    const all = siblings(runs, meta, runId);
    const text = (id: string) => byId.get(id) ? promptOf(byId.get(id)!).text : "";
    const mine = text(runId);
    let list: string[];
    let index: number;
    if (side === "bot") {
      list = all.filter((id) => text(id) === mine);
      index = list.indexOf(runId);
    } else {
      const groups = [...new Set(all.map(text))];
      // Each edit is one version; going to it shows its newest answer.
      list = groups.map((group) => all.filter((id) => text(id) === group).at(-1)!);
      index = groups.indexOf(mine);
    }
    if (list.length < 2 || index < 0) return null;
    return { index, count: list.length, busy,
      go: (next: number) => { const target = list[next]; if (target) act(() => chatApi.switchBranch(conversationId, target)); } };
  }

  const pinnedKey = meta.pinned ? messageKey(meta.pinned.runId, meta.pinned.side) : null;
  const pinEntry = (key: string, runId: string, side: "user" | "bot"): MenuEntry => pinnedKey === key
    ? { id: "unpin", label: t("chatui.transcript.unpin"), icon: <PinOff size={15} />, run: () => act(async () => {
      const previous = meta.pinned;
      await chatApi.pin(conversationId, null);
      requestChat({ type: "toast", text: t("chatui.heading.unpinned"), undo: () => act(() => chatApi.pin(conversationId, previous)) });
    }) }
    : { id: "pin", label: t("chatui.transcript.pin"), icon: <Pin size={15} />, run: () => act(() => chatApi.pin(conversationId, { runId, side })) };
  const react = (key: string, runId: string) => (reaction: string) => {
    if (reaction === "yes" && props.approveByReaction?.(runId)) return;
    act(() => chatApi.react(conversationId, key, reaction));
  };

  // Back in a chat with new replies: the message that started them, a click from its place.
  const [contextClosed, setContextClosed] = useState(false);
  useEffect(() => setContextClosed(false), [conversationId, props.seenBefore]);
  const firstUnread = props.seenBefore ? shown[shown.findIndex((turn) => turn.id === props.seenBefore) + 1] : undefined;
  // GP-06: how many replies came while the person was away, said once under "New" when there are several.
  const missed = props.seenBefore ? shown.length - shown.findIndex((turn) => turn.id === props.seenBefore) - 1 : 0;
  const unreadPrompt = firstUnread && promptOf(firstUnread).text.trim() ? promptOf(firstUnread).text : null;
  const sourceKey = unreadPrompt && firstUnread ? messageKey(firstUnread.id, "user") : null;
  // Whether the message the new replies answer shows on screen; until measured, it counts as shown (no flash of the card).
  const [sourceInView, setSourceInView] = useState(true);
  useEffect(() => {
    const root = scroller.current;
    if (!root || !sourceKey) return;
    const element = root.querySelector(`[data-message="${CSS.escape(sourceKey)}"]`);
    if (!element) { setSourceInView(false); return; }
    const observer = new IntersectionObserver(([entry]) => setSourceInView(!!entry?.isIntersecting), { root });
    observer.observe(element);
    return () => observer.disconnect();
  }, [sourceKey, shown.length]);
  let previousTime: number | null = null;
  // Only the latest summary offers a new chat.
  const latestFresh = [...shown].reverse().find((turn, index) => meta.links[turn.id]?.fresh && index < shown.length - 1 && meta.summaries[turn.id])?.id;
  // Features' rows that belong to no turn (a skipped member, a queued room message), placed by time among the shown turns.
  const featureRows = timelineSources.entries().flatMap((source) => source.rows(crew)).slice().sort((a, b) => a.at - b.at);
  let nextRow = 0;
  const rowsUntil = (at: number) => { const rows: ReactNode[] = []; while (nextRow < featureRows.length && featureRows[nextRow]!.at <= at) { const row = featureRows[nextRow++]!; rows.push(<Fragment key={`row-${row.key}`}>{row.node}</Fragment>); } return rows; };
  const marks = turnDecorations.entries();
  // A channel's bots, mentioned in your messages as the message box shows them.
  const channel = crew.channel;
  const mentions = mentionPattern(channel ? crew.roster.bots.filter((bot) => bot.id === channel.leadId || channel.memberIds.includes(bot.id)).flatMap((bot) => [bot.name, crewAgentName(bot)]) : []);
  // Features' entries in a message's menu, before the menu's last group (Copy message ID).
  const featureEntries = (message: MessageMenuProps): MenuEntry[] => {
    const entries = messageMenuEntries(message);
    return entries.length ? [{ kind: "separator", id: "sep-features" }, ...entries.map((entry): MenuEntry => ({ id: `feature-${entry.id}`, label: entry.label(message),
      hint: entry.hint?.(message), icon: entry.icon, danger: entry.danger, run: () => act(async () => { await entry.run(message); }) }))] : [];
  };
  const emptyNode = (() => {
    if (onScreen.length) return null;
    const here = { chat, bot: crew.bot, channel: crew.channel, view: crew };
    const entries = emptyStates.entries().filter((entry) => (entry.appliesTo ?? ["bot", "channel"]).includes(chat.kind));
    const rendered = entries.map((entry) => ({ entry, node: entry.render(here) })).filter(({ node }) => node !== null && node !== undefined && node !== false);
    const replacing = rendered.find(({ entry }) => entry.replace);
    if (replacing) return <Fragment key={`empty-${replacing.entry.id}`}>{replacing.node}</Fragment>;
    return <>{props.empty}{rendered.map(({ entry, node }) => <Fragment key={`empty-${entry.id}`}>{node}</Fragment>)}</>;
  })();
  return <div className="crew-transcript-wrap relative flex min-h-0 flex-1 flex-col"><div ref={scroller} className="crew-transcript" role="log" aria-label={t("chatui.transcript.label")}
    onScroll={(event) => {
      const element = event.currentTarget;
      const end = element.scrollHeight - element.scrollTop - element.clientHeight <= FOLLOW_SLACK;
      follow.current = end;
      if (end !== atEnd) setAtEnd(end);
    }}>
    <div className="crew-transcript-column">
      {hiddenCount > 0 && <div ref={top} className="crew-earlier"><Button variant="ghost" size="sm" onClick={() => setLimit((current) => current + WINDOW)}>{t("chatui.transcript.earlier")}</Button></div>}
      {emptyNode}
      {shown.map((turn, position) => {
        const runId = turn.id;
        const running = props.activeRunId === runId;
        const prompt = promptOf(turn);
        const time = turnTime(turn);
        const separator = time !== null && (previousTime === null || !sameDay(previousTime, time) || time - previousTime > 6 * 3_600_000);
        if (time !== null) previousTime = time;
        const link = meta.links[runId];
        const latest = position === shown.length - 1;
        const userKey = messageKey(runId, "user");
        const botKey = messageKey(runId, "bot");
        const reply = replyText(turn.events);
        const fresh = link?.fresh && position > 0;
        const unread = props.seenBefore !== null && shown[position - 1]?.id === props.seenBefore && !running;
        const userMenu: MenuEntry[] = [
          { id: "copy", label: t("chatui.actions.copy"), icon: <Copy size={15} />, run: () => act(() => copy(prompt.text)) },
          ...(!busy && !props.limited && prompt.text.trim() ? [{ id: "edit", label: t("chatui.message.edit"), hint: t("chatui.transcript.editHint"), icon: <SquarePen size={15} />, run: () => setEditing(runId) }] : []),
          pinEntry(userKey, runId, "user"),
          ...featureEntries({ side: "user", turn, text: prompt.text, speaker: props.speakerOf(runId), chat, conversationId, running, view: crew }),
          { kind: "separator", id: "sep" },
          { id: "id", label: t("chatui.transcript.copyId"), icon: <Hash size={15} />, run: () => act(() => copy(userKey)) },
        ];
        const botMenu: MenuEntry[] = [
          { id: "raw", label: raw.has(runId) ? t("chatui.transcript.showRendered") : t("chatui.transcript.showSource"), icon: <FileCode size={15} />,
            run: () => setRaw((current) => { const next = new Set(current); if (!next.delete(runId)) next.add(runId); return next; }) },
          { id: "download", label: t("chatui.heading.download"), icon: <Download size={15} />, run: () => act(() => chatApi.saveMarkdown(conversationId, runId)) },
          ...(latest && !busy && !props.limited && prompt.text.trim() ? [{ id: "regenerate", label: t("chatui.transcript.regenerate"), icon: <RefreshCw size={15} />, run: () => act(() => chatApi.regenerate(chat, runId)) }] : []),
          pinEntry(botKey, runId, "bot"),
          ...(props.limited ? [] : [{ id: "fork", label: t("chatui.transcript.fork"), icon: <GitFork size={15} />, disabled: busy,
            run: () => act(async () => props.openFork(await chatApi.fork(chat, runId))) }]),
          ...featureEntries({ side: "bot", turn, text: reply, speaker: props.speakerOf(runId), chat, conversationId, running, view: crew }),
          { kind: "separator", id: "sep" },
          { id: "id", label: t("chatui.transcript.copyId"), icon: <Hash size={15} />, run: () => act(() => copy(botKey)) },
        ];
        const markProps = { turn, running, view: crew };
        const hidePrompt = marks.some((mark) => mark.hidePrompt?.(markProps));
        const hideReply = marks.some((mark) => mark.hideReply?.(markProps));
        const segments = segmentsOf(turn).map((segment) => segment.kind === "text" ? { ...segment, text: marks.reduce((text, mark) => mark.text ? mark.text(text, markProps) : text, segment.text) } : segment);
        return <Fragment key={runId}>
          {rowsUntil(turn.events[0]?.ts ?? Number.POSITIVE_INFINITY)}
          {separator && <div className="crew-day" role="separator">{dayLabel(time!)}</div>}
          {fresh && <div className="crew-fresh-divider" role="separator" title={t("chatui.transcript.freshHint")}>
            {meta.summaries[runId] ? t("chatui.transcript.summarized") : t("chatui.transcript.fresh")}</div>}
          {/* After a summary, a new chat costs less than carrying the summary along. */}
          {fresh && meta.summaries[runId] && crew.bot && latestFresh === runId && <p className="crew-fresh-offer">
            {t("chatActions.newChatSaves")}<button type="button" className="crew-card-link" onClick={() => void shell.newThread(crew.bot!.id)}>{t("chatActions.newChat")}</button></p>}
          <MessageBoundary text={`${prompt.text}\n\n${reply}`}><article className="crew-row-gap crew-turn space-y-4" data-testid="turn" data-latest={latest || undefined} data-speaker={props.speakerOf(runId)?.id} aria-label={t("chatui.transcript.messageN", { n: position + 1 })}>
            {turn.loadError && <p role="alert" className="text-sm text-muted">{turn.loadError}</p>}
            {marks.map((mark) => mark.above ? <Fragment key={`above-${mark.id}`}>{mark.above(markProps)}</Fragment> : null)}
            {/* Features may draw a prompt they own (an automation's request) instead of the usual message. */}
            {!hidePrompt && (prompt.text || prompt.attachments.length > 0) && promptRenderers.entries().reduce<ReactNode>((bubble, entry) =>
              <Fragment key={entry.id}>{entry.render({ turn, prompt: prompt.text, bubble, view: crew })}</Fragment>,
              <UserMessage runId={runId} text={prompt.text} parts={link?.parts && link.parts.join("\n\n") === prompt.text ? link.parts : undefined} attachments={prompt.attachments} ts={prompt.ts}
              pinned={pinnedKey === userKey} reactions={meta.reactions[userKey] ?? []} versions={versionsOf(runId, "user")}
              editing={editing === runId} setEditing={(value) => setEditing(value ? runId : null)}
              edit={(text) => act(() => chatApi.edit(chat, runId, text))} copy={() => copy(prompt.text)} menu={userMenu}
              react={react(userKey, runId)} openFile={props.openFile} mentions={mentions} openQuote={(quote) => revealQuote(quote, runId)} />)}
            {/* "New" sits at the first reply that came while the person was away (their own message above it is not news). */}
            {unread && !hideReply && <div className="crew-new-divider" role="separator" aria-label={t("inbox.newReplies")}><span>{t("chatui.transcript.new")}</span></div>}
            {unread && !hideReply && missed >= 3 && <p className="crew-missed-note" role="note" aria-label={t("inbox.missedTitle")}>{t("inbox.missed", { count: missed })}</p>}
            {!hideReply && <BotMessage head={marks.map((mark) => mark.head ? <Fragment key={`head-${mark.id}`}>{mark.head(markProps)}</Fragment> : null)} runId={runId} speaker={props.speakerOf(runId)} model={answeredOn(turn, props.speakerOf(runId))} ts={turn.events.find((event) => event.type === "text" || event.type === "tool_start")?.ts ?? time}
              running={running} segments={segments} raw={raw.has(runId)}
              activity={props.renderActivity(turn, running)} cards={props.renderCards(turn, running)}
              footer={messageFooters.entries().map((entry) => <Fragment key={`footer-${entry.id}`}>{entry.render({ turn, text: reply, running, speaker: props.speakerOf(runId), view: crew })}</Fragment>)}
              ending={props.renderEnding(turn, latest, position < shown.length - 1)} turnActions={running ? null : props.renderTurnActions?.(turn)} markdown={props.markdown}
              cost={running ? 0 : turn.events.reduce((sum, event) => sum + (event.type === "turn" ? event.costUsd ?? 0 : 0), 0)}
              pinned={pinnedKey === botKey} reactions={meta.reactions[botKey] ?? []} forks={meta.forks[botKey] ?? []}
              versions={versionsOf(runId, "bot")} copy={() => copy(reply)} reply={() => props.reply(reply)} react={react(botKey, runId)}
              menu={botMenu} openFork={props.openFork} />}
            {marks.map((mark) => mark.below ? <Fragment key={`below-${mark.id}`}>{mark.below(markProps)}</Fragment> : null)}
          </article></MessageBoundary>
        </Fragment>;
      })}
      {rowsUntil(Number.POSITIVE_INFINITY)}
      {props.after}
    </div>
    </div>
    {/* Over the top of the log, only while the message the new replies answer is out of view: in view, it is already there to read. */}
    {unreadPrompt && !contextClosed && !sourceInView && <div className="crew-unread-card" role="note" aria-label={t("chatui.transcript.unreadLabel")}>
      <span className="min-w-0 flex-1"><span className="block text-[12px] text-muted">{t("chatui.transcript.unreadTitle")}</span><span className="block truncate text-[13px]">{unreadPrompt}</span></span>
      <Button variant="ghost" size="sm" onClick={() => reveal(messageKey(firstUnread!.id, "user"))}>{t("chatui.message.goToSource")}</Button>
      <IconButton size={24} label={t("chatui.transcript.close")} icon={<X size={14} />} onClick={() => setContextClosed(true)} />
    </div>}
    {/* Its own row under the conversation, just above the message box: it never covers a line of text. */}
    {!atEnd && onScreen.length > 0 && <div className="crew-jump-row"><button type="button" className="crew-jump" onClick={scrollToEnd}><ArrowDown size={14} aria-hidden="true" />{t("chatui.transcript.jump")}</button></div>}
  </div>;
}

/** The model a turn ran on, when it differs from its bot's own (the head names it then). */
function answeredOn(turn: Turn, speaker: CrewBot | undefined): string | undefined {
  const start = turn.events.find((event) => event.type === "run_start");
  const model = start?.type === "run_start" ? start.model : undefined;
  return model && speaker && model !== speaker.model ? model : undefined;
}

/** Marks each bot reply that follows the same bot's reply with nothing of the person's between them. */
function joinConsecutive(root: HTMLElement | null): void {
  if (!root) return;
  let previous: string | null = null;
  for (const turn of root.querySelectorAll<HTMLElement>("article[data-testid='turn']")) {
    const reply = turn.querySelector<HTMLElement>(".crew-msg-bot");
    const asked = turn.querySelector("[data-message$=':user'], .crew-msg-user") !== null;
    const speaker = turn.dataset.speaker ?? null;
    const joined = !!reply && !asked && speaker !== null && speaker === previous;
    if (reply) { if (joined) reply.dataset.continued = ""; else delete reply.dataset.continued; }
    previous = reply ? speaker : asked ? null : previous;
  }
}
