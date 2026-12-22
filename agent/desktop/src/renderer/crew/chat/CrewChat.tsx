import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { threadsOf } from "../sidebar/model.js";
import { threadRefLink } from "../composer/thread-refs.js";
import { crewAgentName, type CrewBot, type CrewChat as CrewChatRef, type SkillSummary, type ToolApproval, type Turn } from "../../../shared.js";
import type { ChatSendOptions } from "../../../crew-chat-types.js";
import { useModelName } from "../../components/ModelPicker.js";
import { messageRenderers } from "../slots/messages.js";
import { composerAccessories, composerAddons, composerBanners, composerChips, composerGoals } from "../slots/composer.js";
import { closeSidePane, sidePanes, useSidePane } from "../slots/side-panes.js";
import { slashCommands } from "../slots/slash.js";
import type { ComposerChipItem, SlashCommandItem } from "../slots/types.js";
import { SidePaneFrame } from "./SidePaneFrame.js";
import { useCrewFeatureEvent, useCrewView } from "../view.js";
import { useCrewShell } from "../shell.js";
import { openThread, threadActions } from "./thread-actions.js";
import { ThreadTabs } from "./ThreadTabs.js";
import { CrewComposer, type ComposerHandle } from "../composer/CrewComposer.js";
import { preparedPrompt, type CommandContext } from "../composer/commands.js";
import { TurnActivity } from "./activity/TurnActivity.js";
import { PresenceLine } from "./activity/PresenceLine.js";
import { ActivityPanel } from "./activity/ActivityPanel.js";
import { closeActivityPanel, useActivityPanelOpen } from "./activity/panel-model.js";
import { PutBack } from "./ending/PutBack.js";
import { turnWroteFiles } from "./ending/put-back.js";
import { TurnEnding, announcement } from "./ending/TurnEnding.js";
import { RichMarkdown } from "./markdown/RichMarkdown.js";
import { ApprovalCard, ApprovalLevelChip, PendingCards, QuestionCard, openFilePane } from "./cards/index.js";
import { SettledApprovals } from "./cards/ApprovalCard.js";
import { FindBar } from "./FindBar.js";
import { SelectionQuote } from "./SelectionQuote.js";
import { ForkPanel, type OpenFork } from "./ForkPanel.js";
import { promptOf } from "./message-model.js";
import { Transcript, type TranscriptHandle } from "./Transcript.js";
import { messageKey } from "../../../crew-chat-branches.js";
import { reportFind, requestChat, takePendingReveal, useChatRequests } from "./commands-bus.js";
import { useChatPreferences } from "./preferences.js";
import { chatApi, problemText, useConversation } from "./useConversation.js";
import "./cards/register.js";
import { useT } from "../locales/use-locale.js";

export interface CrewChatProps {
  chat: CrewChatRef;
  conversationId: string;
  turns: Turn[];
  speakerOf(runId: string): CrewBot | undefined;
  /** The bot that answers by default (the bot, or the channel's lead). */
  lead: CrewBot | undefined;
  /** This chat's message is being handed to the host. */
  starting: boolean;
  signingIn: boolean;
  review: ToolApproval | undefined;
  notice?: ReactNode;
  status: ReactNode;
  openFile(path: string): void;
  composerRef: React.RefObject<ComposerHandle | null>;
  empty: ReactNode;
}

/** One bot's or channel's conversation: find, transcript, cards, and the message box. */
export function CrewChat(props: CrewChatProps) {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const { chat, conversationId, turns, lead } = props;
  const modelName = useModelName();
  const runs = useMemo(() => turns.map((turn) => turn.id), [turns]);
  const { meta, queue, path, loaded } = useConversation(conversationId, runs);
  const activeRunId = view.state.active.find((run) => run.conversationId === conversationId)?.runId ?? null;
  const running = activeRunId !== null;
  const waiting = view.state.queued.some((entry) => entry.conversationId === conversationId);
  const working = running || waiting || props.starting;
  const transcript = useRef<TranscriptHandle>(null);
  const column = useRef<HTMLDivElement>(null);
  const [finding, setFinding] = useState(false);
  const [searchAll, setSearchAll] = useState(false);
  const [fork, setFork] = useState<OpenFork | null>(null);
  const [skills, setSkills] = useState<SkillSummary[]>([]);
  const [context, setContext] = useState<{ tokens: number; model: string | null }>({ tokens: 0, model: null });
  const [spoken, setSpoken] = useState("");
  const [seenBefore, setSeenBefore] = useState<string | null>(null);
  const activityOpen = useActivityPanelOpen(conversationId);
  const side = useSidePane(conversationId);
  const sidePane = side ? sidePanes.entries().find((entry) => entry.id === side.id) : undefined;
  // One pane beside the chat at a time: a side pane (a file, a picture, a feature's) or the Activity panel.
  useEffect(() => { if (side) closeActivityPanel(); }, [side?.nonce]);
  useEffect(() => { if (activityOpen) closeSidePane(conversationId); }, [activityOpen]);
  const chips = useFeatureChips(chat, view);
  const commands = useFeatureCommands(chat, view);
  const preferences = useChatPreferences();
  const [suggestion, setSuggestion] = useState<string | null>(null);
  const name = view.bot?.name ?? view.channel?.name ?? t("chatui.fork.theBot");
  const reviews = view.reviews.filter((entry) => entry.conversationId === conversationId);
  const pathKey = path.join(",");
  const lastRun = path.at(-1) ?? null;

  useEffect(() => { setFinding(false); setFork(null); }, [conversationId]);
  // A skill written or switched in the Skills section is a /command at once, not after the next run.
  const [skillsChanged, setSkillsChanged] = useState(0);
  useCrewFeatureEvent("skills", "changed", () => setSkillsChanged((value) => value + 1));
  useEffect(() => { void window.desktop.skills(conversationId).then(setSkills, () => setSkills([])); }, [conversationId, running, skillsChanged]);
  useEffect(() => { void chatApi.context(conversationId).then(setContext, () => {}); }, [conversationId, running, pathKey]);
  // The "New" divider marks the first reply the user had not seen when they opened the chat.
  useEffect(() => { if (loaded) setSeenBefore(meta.lastSeen && meta.lastSeen !== lastRun ? meta.lastSeen : null); }, [loaded, conversationId]);
  useEffect(() => {
    if (!loaded || running || !lastRun || meta.lastSeen === lastRun) return;
    void chatApi.seen(conversationId, lastRun).catch(() => {});
  }, [loaded, running, lastRun, conversationId, meta.lastSeen]);
  // One suggested next message per reply, when the user turned suggestions on.
  useEffect(() => {
    setSuggestion(null);
    if (!preferences.suggestReplies || working || !lastRun) return;
    let current = true;
    void chatApi.suggest(chat).then((text) => { if (current) setSuggestion(text); }, () => {});
    return () => { current = false; };
  }, [preferences.suggestReplies, working, lastRun, conversationId]);
  // Screen readers hear how each turn ended.
  const previousActive = useRef<string | null>(null);
  useEffect(() => {
    const ended = previousActive.current;
    previousActive.current = activeRunId;
    if (!ended || ended === activeRunId) return;
    const turn = turns.find((entry) => entry.id === ended);
    // The outcome only: the reply itself is in the log (role="log"), so it is never read twice.
    if (turn) setSpoken((announcement(turn, props.speakerOf(ended)?.name ?? name) ?? "").replace(/: [\s\S]*$/, ""));
  }, [activeRunId, turns]);
  useEffect(() => { if (!spoken) return; const timer = setTimeout(() => setSpoken(""), 1500); return () => clearTimeout(timer); }, [spoken]);
  useEffect(() => { if (reviews.length) setSpoken(t("chatui.chat.needsApproval", { name: props.speakerOf(activeRunId ?? "")?.name ?? name })); }, [reviews.length]);

  const report = view.report;
  const act = (action: () => Promise<unknown>) => void action().catch((error) => report(problemText(error)));
  const send = useCallback(async (text: string, options: ChatSendOptions) => {
    await chatApi.send(chat, text, options);
    transcript.current?.scrollToEnd();
    void view.refresh();
  }, [chat, view]);
  const startFresh = async (text: string) => {
    await chatApi.startFresh(conversationId);
    if (text.trim()) await send(text, {});
  };
  useEffect(() => { reportFind(conversationId, finding); }, [conversationId, finding]);
  useEffect(() => () => reportFind(conversationId, null), [conversationId]);
  // A message shown from elsewhere (Show in chat) waits for its turns to load.
  useEffect(() => {
    if (!turns.length) return;
    const pending = takePendingReveal(conversationId);
    const key = pending ? messageOf(pending) : null;
    if (key) requestAnimationFrame(() => transcript.current?.reveal(key));
  }, [conversationId, turns.length > 0]);
  /** A message key, or `widget:<id>` for the reply that showed that widget (a Library page). */
  const messageOf = (key: string): string | null => {
    if (!key.startsWith("widget:")) return key;
    const id = key.slice(7);
    const turn = turns.find((entry) => entry.events.some((event) => event.type === "tool_end" && event.name === "show_widget" && event.output.includes(id)));
    return turn ? messageKey(turn.id, "bot") : null;
  };
  useChatRequests((request) => {
    if (request.conversationId && request.conversationId !== conversationId) return;
    if (request.type === "find") setFinding(true);
    else if (request.type === "close-find") setFinding(false);
    else if (request.type === "focus") props.composerRef.current?.focus();
    else if (request.type === "start-fresh") { if (!working) act(() => startFresh("")); }
    else if (request.type === "compact") act(() => chatApi.compact(chat));
    else if (request.type === "reveal") { const key = messageOf(request.key); if (key) transcript.current?.reveal(key); }
  });
  useEffect(() => {
    // Find, focus and start fresh come through the window's shortcut registry as chat requests.
    const keys = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented && fork && !(event.target as HTMLElement).closest("textarea, input")) setFork(null);
    };
    window.addEventListener("keydown", keys);
    return () => window.removeEventListener("keydown", keys);
  });

  // One goal concept: a feature that runs goals for this chat (automations for a bot, the team goal run for a channel) takes them.
  const goalOwner = composerGoals.entries().find((entry) => entry.applies({ chat, view }));
  const startGoal = goalOwner ? (text: string) => goalOwner.start(text, { chat, view }) : undefined;
  const latestReply = [...path].reverse().find((id) => turns.find((turn) => turn.id === id)?.events.some((event) => event.type === "text"));
  // Only the latest turn that changed files keeps "Put files back" in view; earlier ones show it on hover.
  const latestFilesTurn = [...path].reverse().find((id) => { const turn = turns.find((entry) => entry.id === id); return !!turn && turnWroteFiles(turn); });
  const command: CommandContext = {
    busy: working,
    hasReply: !!latestReply,
    startFresh,
    compact: async () => { await chatApi.compact(chat); },
    fork: async () => { if (latestReply) setFork({ ...await chatApi.fork(chat, latestReply), runId: latestReply }); },
    sideQuestion: async (text) => {
      if (!latestReply) throw new Error(t("chatui.chat.sideNeedsReply"));
      const side = await chatApi.fork(chat, latestReply, { side: true });
      setFork({ ...side, runId: latestReply, side: true, title: t("chatui.fork.sideQuestion") });
      if (text.trim()) await chatApi.send(chat, text, { conversationId: side.conversationId });
    },
    openContext: () => document.querySelector<HTMLButtonElement>("[data-context-button]")?.click(),
    goal: async (text) => {
      if (!text.trim()) throw new Error(t("chatui.chat.goalNeedsText"));
      if (startGoal) { await startGoal(text.trim()); return; }
      await send(`${text}\n\n(Work until this goal is complete. Keep going without asking me unless you are blocked, and say "Goal complete" when it is done.)`, {});
    },
    // A skill review asked while the bot works waits for the turn to end instead of steering it.
    prompt: async (kind, text) => {
      await send(preparedPrompt(kind, text, name), kind === "refine" && working ? { mode: "queue" } : {});
      if (kind === "refine" && working) requestChat({ type: "toast", text: t("chatActions.refineLater") });
    },
    ...(() => {
      const open = openThread(view);
      if (!open || open.conversationId !== conversationId) return {};
      const actions = threadActions(open.bot, open.conversationId, view, shell);
      return { thread: { archive: actions.archive, remove: async () => { await actions.remove(); } } };
    })(),
  };

  const hiddenTools = useMemo(() => new Set(messageRenderers.entries().flatMap((entry) => "tool" in entry ? [entry.tool] : [])), []);
  const toolCards = (turn: Turn, isRunning: boolean) => {
    const renderers = messageRenderers.entries();
    const tools = new Map<string, { name: string; args: Record<string, unknown>; output: string; done: boolean; error: boolean }>();
    for (const event of turn.events) {
      if (event.type === "tool_start") tools.set(event.id, { name: event.name, args: event.args, output: "", done: false, error: false });
      if (event.type === "tool_update") { const tool = tools.get(event.id); if (tool) tool.output = event.output; }
      if (event.type === "tool_end") { const tool = tools.get(event.id); if (tool) Object.assign(tool, { output: event.output, done: true, error: event.isError }); }
    }
    const cards = [...tools.entries()].flatMap(([id, tool]) => {
      const entry = renderers.find((item) => "tool" in item && item.tool === tool.name);
      return entry && "tool" in entry ? [<Fragment key={`tool-${id}`}>{entry.render({ tool, toolId: id, turn, running: isRunning, view })}</Fragment>] : [];
    });
    const events = turn.events.flatMap((event) => renderers.flatMap((entry) => "event" in entry && entry.event === event.type
      ? [<Fragment key={`event-${entry.id}-${event.seq}`}>{entry.render({ event, turn, running: isRunning, view })}</Fragment>] : []));
    const question = turn.events.findLast((event) => event.type === "question");
    const index = path.indexOf(turn.id);
    const next = index >= 0 ? turns.find((entry) => entry.id === path[index + 1]) : undefined;
    const ended = turn.events.findLast((event) => event.type === "run_end");
    return <>
      {cards}
      <SettledApprovals records={turn.approvals} />
      {question?.type === "question" && <QuestionCard question={question} botName={props.speakerOf(turn.id)?.name ?? name} running={working}
        answered={next ? promptOf(next).text || null : null} stopped={ended?.type === "run_end" && ended.status === "aborted"}
        answer={(text) => act(() => send(text, {}))} />}
      {events}
    </>;
  };

  const queuedCount = queue.items.length;
  const contextWindow = (() => {
    const model = view.state.models.find((entry) => entry.id === (context.model ?? lead?.model) || entry.resolvesTo?.id === context.model);
    return model?.contextWindow ?? null;
  })();
  const percent = contextWindow && context.tokens ? Math.min(100, Math.round((context.tokens / contextWindow) * 100)) : null;
  // "#" in a bot's chat references its other threads.
  const threadRefs = view.bot ? threadsOf(view.bot, view.state.conversations).filter((entry) => entry.id !== conversationId)
    .map((entry) => ({ id: entry.id, title: entry.title, link: threadRefLink(view.bot!.id, entry.id) })) : undefined;
  const mentionable = view.channel ? view.roster.bots.filter((bot) => bot.id === view.channel!.leadId || view.channel!.memberIds.includes(bot.id))
    .map((bot) => ({ name: bot.name, handle: crewAgentName(bot), role: bot.role })) : [];
  const review = props.review;

  return <div className="flex min-h-0 flex-1">
    <div ref={column} className="crew-chat-column flex min-w-0 flex-1 flex-col" data-blank={!path.length && !working && !finding ? "" : undefined}
      data-finding={searchAll ? "" : undefined}>
      {finding && <FindBar conversationId={conversationId} root={column} close={() => { setFinding(false); props.composerRef.current?.focus(); }}
        onSearch={setSearchAll} openBranch={(runId) => act(() => chatApi.switchBranch(conversationId, runId))} />}
      {view.bot && !view.channel && <ThreadTabs bot={view.bot} view={view} />}
      <div className="px-7"><div className="mx-auto max-w-[760px]"><PendingCards conversationId={conversationId} botName={name} /></div></div>
      <Transcript ref={transcript} chat={chat} conversationId={conversationId} turns={turns} path={path} meta={meta} speakerOf={props.speakerOf}
        activeRunId={activeRunId} busy={working} showAll={searchAll} seenBefore={seenBefore}
        reply={(quote) => props.composerRef.current?.reply(quote)} openFile={(file) => openFilePane(conversationId, file)}
        openFork={(next) => setFork({ ...next, runId: "" })} report={report}
        approveByReaction={(runId) => {
          if (runId !== activeRunId || !review) return false;
          act(() => window.desktop.decideTool(review.id, "allow-once"));
          return true;
        }}
        renderActivity={(turn, isRunning) => <TurnActivity turn={turn} running={isRunning} speaker={props.speakerOf(turn.id)} bots={view.roster.bots} queuedCount={queuedCount} hiddenTools={hiddenTools} />}
        renderCards={toolCards}
        renderEnding={(turn, latest, later) => {
          const prompt = promptOf(turn);
          // A feature that draws a turn's error as its own card (a usage limit, for example) replaces the ending row.
          const replaced = turn.events.some((event) => event.type === "error" && messageRenderers.entries().some((entry) => "event" in entry && entry.event === "error" && entry.replaces?.(event)));
          return <>{!replaced && <TurnEnding turn={turn} latest={latest && !working} laterMessages={later} speakerName={props.speakerOf(turn.id)?.name ?? name}
            models={view.state.models} openCredits={() => act(() => window.desktop.openCredits())}
            retry={() => act(async () => { try { await chatApi.regenerate(chat, turn.id); } catch { await send(prompt.text, {}); } })}
            switchModel={(model) => act(() => send(prompt.text, { model }))}
            continueRun={() => act(() => send(t("chatui.end.continuePrompt"), {}))} />}</>;
        }}
        renderTurnActions={(turn) => turnWroteFiles(turn)
          ? <PutBack chat={chat} conversationId={conversationId} turn={turn} working={working} pinned={turn.id === latestFilesTurn} report={report} /> : null}
        markdown={(text, streaming) => <RichMarkdown content={text} streaming={streaming} conversationId={conversationId} botNames={view.roster.bots.map((bot) => bot.name)}
          onInsert={(value) => props.composerRef.current?.insert(value)} onOpenFile={(file) => openFilePane(conversationId, file)} />}
        empty={props.empty}
        after={<>{running && activeRunId ? <div className="-mt-2"><PresenceLine turn={turns.find((turn) => turn.id === activeRunId) ?? { id: activeRunId, index: 0, events: [] }}
          speaker={props.speakerOf(activeRunId)} running stepsShown chat={chat} models={view.state.models} report={report} /></div>
          : queuedCount > 0 && <p className="mt-6 text-[12px] text-muted">{queue.paused ? t("chatui.chat.queuedWait") : ""}</p>}
          {/* A waiting approval sits in the conversation, under the turn that asked; the message box stays open (typing steers). */}
          {review && <div className="crew-msg-column mt-4"><ApprovalCard key={review.id} review={review} botName={props.speakerOf(activeRunId ?? "")?.name ?? name}
            position={{ index: reviews.indexOf(review) + 1, count: reviews.length }} focusComposer={() => props.composerRef.current?.focus()}
            decide={(decision) => window.desktop.decideTool(review.id, decision)}
            cancelTurn={() => act(() => window.desktop.stop(conversationId))} perRequest /></div>}</>} />
      <SelectionQuote root={column} quote={(text) => props.composerRef.current?.reply(text)} cite={(text, comment, send) => props.composerRef.current?.cite(text, comment, send)} />
      <p className="sr-only" aria-live="polite" role="status">{spoken}</p>
      <div className="crew-dock mx-auto w-full max-w-[816px] shrink-0 px-7 pb-5 pt-3">
        {props.notice}
        <CrewComposer ref={props.composerRef} draftKey={conversationId} conversationId={conversationId} name={view.bot?.name ?? view.channel?.name ?? t("crew.app.theChannel")}
          jumpToQuote={(quote) => transcript.current?.revealQuote(quote)} fresh={!path.length}
          mentionable={mentionable} threadRefs={threadRefs} skills={skills} models={view.state.models} botModel={lead?.model ?? ""} modelName={modelName}
          connected={view.state.connected && !props.signingIn} working={working} running={running} steersByDefault={chat.kind !== "channel"}
          queue={queue} context={{ percent, tokens: context.tokens, window: contextWindow }}
          send={send} startGoal={startGoal} stop={() => act(() => window.desktop.stop(conversationId))} editLast={() => transcript.current?.editLast() ?? false} command={command}
          inside={composerBanners.entries().filter((entry) => entry.inside).map((entry) => <Fragment key={entry.id}>{entry.render({ chat, view })}</Fragment>)}
          above={<>{composerBanners.entries().filter((entry) => !entry.inside).map((entry) => <Fragment key={entry.id}>{entry.render({ chat, view })}</Fragment>)}</>}
          accessories={<><ApprovalLevelChip conversationId={conversationId} botName={name} />
            {composerAccessories.entries().map((entry) => <Fragment key={entry.id}>{entry.render({ chat, view })}</Fragment>)}</>}
          addons={(field) => composerAddons.entries().map((addon) => addon.render ? <Fragment key={addon.id}>{addon.render({ chat, view, ...field })}</Fragment> : null)}
          idlePlaceholder={composerAddons.entries().reduce<string | undefined>((found, addon) => found ?? addon.placeholder?.({ chat, view }), undefined)}
          mentionMenu={!(chat.kind === "channel" && composerAddons.entries().some((addon) => addon.mentions))}
          chips={chips} extraCommands={commands}
          suggestion={suggestion} dismissSuggestion={() => setSuggestion(null)}
          status={props.status} />
      </div>
    </div>
    {side && sidePane && <SidePaneFrame key={`${conversationId}:${side.nonce}`} pane={sidePane}
      props={{ chat, conversationId, payload: side.payload, view, close: () => closeSidePane(conversationId) }} />}
    {activityOpen && <ActivityPanel conversationId={conversationId} turns={turns} close={closeActivityPanel} />}
    {fork && <ForkPanel fork={fork} chat={chat} speaker={lead} close={() => setFork(null)} report={report} />}
  </div>;
}


/** Every chip source's chips for the open chat; the sources are fixed at load, so the hooks run in one order. */
function useFeatureChips(chat: CrewChatRef, view: ReturnType<typeof useCrewView>): ComposerChipItem[] {
  return composerChips.entries().flatMap((source) => source.use({ chat, view }));
}
/** Every slash source's commands for the open chat, in the same fixed hook order. */
function useFeatureCommands(chat: CrewChatRef, view: ReturnType<typeof useCrewView>): SlashCommandItem[] {
  return slashCommands.entries().flatMap((source) => source.use({ chat, view }));
}
