/**
 * A cloud session's chat, the same in the classic app and Crew: chat first, no terminal. Its turns
 * draw with the classic transcript's `TurnView` (steps, thinking, todos, steering, the ending), the
 * message box is the shared `ChatComposer` (Enter steers a working turn, Stop stops it), and a bar
 * on top says what the machine is doing (sleeping, waking up, working, kept on) with the session's menu.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowUp, MoreHorizontal } from "lucide-react";
import type { CloudAgent } from "../../../cloud-types.js";
import { ChatComposer } from "../../components/ChatComposer.js";
import { TurnView } from "../../components/TurnView.js";
import { Dialog as UiDialog, IconButton, Menu, useMenu } from "../../ui/index.js";
import { CloudFiles, openCloudFiles, takeFilesRequest, useFilesRequest } from "./files.js";
import { useT } from "../locales/use-locale.js";
import { cloudState, cloudStateWord, lastRunLine, scheduleSummary, turnOf, workspacePath } from "./model.js";
import { TurnFiles } from "../chat/cards/TurnFiles.js";
import { CloudMark, ProblemLine, whenText } from "./parts.js";
import { useCloudMenu, type CloudMenuOptions } from "./menu.js";
import { cloudCall, CloudError, loadCloud, loadEarlier, openSession, rememberAgent, sendToSession, steerLanded, useCloudSession, useCloudStore } from "./store.js";

/** About how long a sleeping machine takes to wake; the bar fills toward it and then waits near the end. */
const WAKE_EXPECTED_MS = 30_000;
/** After this long waking, the bar gives way to a line with a retry. */
const WAKE_GIVE_UP_MS = 180_000;

function WakeBar({ since }: { since: number }) {
  const t = useT();
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 500); return () => clearInterval(timer); }, []);
  const elapsed = now - since;
  // Fills to 90% over the expected time, then creeps: it never claims to be done before it is.
  const percent = Math.min(97, elapsed < WAKE_EXPECTED_MS ? (elapsed / WAKE_EXPECTED_MS) * 90 : 90 + (1 - Math.exp(-(elapsed - WAKE_EXPECTED_MS) / 60_000)) * 7);
  return <div className="cloud-wake" role="status" data-testid="cloud-waking">
    <span>{t("cloud.chat.waking")}</span>
    <span className="cloud-wake-track" role="progressbar" aria-label={t("cloud.chat.waking")} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(percent)}>
      <span className="cloud-wake-fill" style={{ inlineSize: `${percent}%` }} />
    </span>
  </div>;
}

export function CloudChat({ agentId, menuOptions = {}, bar = true }: {
  agentId: string; menuOptions?: Omit<CloudMenuOptions, "failed">;
  /** The state bar with the menu (Crew's cloud header and panel carry these instead). */
  bar?: boolean;
}) {
  const t = useT();
  const store = useCloudStore();
  const agent: CloudAgent | undefined = store.agents.find((entry) => entry.agentId === agentId);
  const session = useCloudSession(agentId);
  const [prompt, setPrompt] = useState("");
  const [problem, setProblem] = useState<CloudError | null>(null);
  const [sending, setSending] = useState(false);
  const [wakeSince, setWakeSince] = useState<number | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const composer = useRef<HTMLTextAreaElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const menuAnchor = useMenu();
  const files = useFilesRequest();
  const [filesOpen, setFilesOpen] = useState<number | null>(null);
  // A request opens the sheet once, also one made just before this chat mounted (a row's Files…).
  useEffect(() => { if (bar && takeFilesRequest(files, agentId)) setFilesOpen(files!.at); }, [files?.at]);
  const menu = useCloudMenu(agent, { ...menuOptions, failed: setProblem });
  const names = useMemo(() => new Map((store.models ?? []).map((model) => [model.slug, model.name])), [store.models]);
  const modelName = (id: string) => names.get(id) ?? id;
  const turns = session?.turns ?? [];
  const lastTurn = turns.at(-1);
  const liveRunId = agent?.activeRunId ?? (lastTurn?.run.live ? lastTurn.run.runId : null);
  const running = !!liveRunId;
  const state = agent ? cloudState(agent) : "sleeping";
  const waking = state === "waking" || (running && agent?.container !== "running" && (lastTurn?.events.length ?? 0) <= 1);
  useEffect(() => { setWakeSince((since) => waking ? since ?? Date.now() : null); }, [waking]);
  useEffect(() => { if (wakeSince === null) return; const timer = setInterval(() => setNow(Date.now()), 5_000); return () => clearInterval(timer); }, [wakeSince]);
  useEffect(() => { bottom.current?.scrollIntoView({ block: "end" }); }, [turns.length, lastTurn?.events.length]);
  useEffect(() => { setProblem(null); setPrompt(""); }, [agentId]);
  useEffect(() => { if (session?.stream?.state === "failed" && session.stream.error) setProblem(new CloudError(session.stream.error)); }, [session?.stream?.state]);
  if (!agent) return <div className="cloud-chat" data-testid="cloud-chat"><p className="m-auto text-sm text-muted" role="status">{t("cloud.chat.loading")}</p></div>;

  const turnOn = () => void cloudCall(window.desktop.cloud.update(agent.agentId, { desired: "running" })).then(rememberAgent, setProblem);
  async function send(text = prompt.trim()) {
    if (!text || sending) return;
    setSending(true); setProblem(null);
    setPrompt("");
    try { await sendToSession(agent!.agentId, text); }
    catch (error) { setPrompt((current) => current || text); setProblem(error as CloudError); }
    finally { setSending(false); }
  }
  async function steer() {
    const text = prompt.trim();
    if (!text || !liveRunId) return;
    setPrompt("");
    try { await cloudCall(window.desktop.cloud.steer(agent!.agentId, liveRunId, text)); }
    catch (error) {
      // The turn ended before the message arrived: it starts the next turn instead.
      // The turn ended before the message arrived: it starts the next turn instead, unless the
      // platform delivered it (a steer sent while waking is queued and delivered): never twice.
      if ((error as CloudError).code === "run_ended") {
        if (!await steerLanded(agent!.agentId, liveRunId, text)) await send(text);
        return;
      }
      setPrompt((current) => current || text); setProblem(error as CloudError);
    }
  }
  const stop = () => { if (liveRunId) void cloudCall(window.desktop.cloud.stop(agent.agentId, liveRunId)).catch((error: CloudError) => setProblem(error)); };
  const schedule = agent.schedule;
  const credits = agent.stoppedForCredits || agent.outOfCredits ? new CloudError({ code: "out_of_credits", status: 402, message: "" }) : null;
  const shown = problem ?? credits ?? session?.problem ?? null;
  const placeholder = agent.desired === "stopped" ? t("cloud.chat.placeholderOff") : running ? t("cloud.chat.placeholderSteer", { name: agent.name }) : t("cloud.chat.placeholder", { name: agent.name });
  return <div className="cloud-chat" data-testid="cloud-chat" data-agent={agent.agentId}>
    {bar && <div className="cloud-bar">
      <CloudMark agent={agent} word />
      {/* One line: a skipped slot, else the next run; the schedule and the last run sit in its tooltip. */}
      {schedule && <span className="cloud-bar-schedule" data-testid="cloud-next-run" data-cloud-outcome={schedule.lastRun?.outcome}
        title={[scheduleSummary(schedule), schedule.lastRun ? lastRunLine(schedule.lastRun, whenText(schedule.lastRun.at)) : ""].filter(Boolean).join("\n")}>
        {schedule.lastRun?.outcome.startsWith("skipped") ? lastRunLine(schedule.lastRun, whenText(schedule.lastRun.at))
          : schedule.enabled && schedule.nextAt ? t("cloud.schedule.next", { when: whenText(schedule.nextAt) }) : t("cloud.schedule.paused")}
      </span>}
      <IconButton size={28} className="ms-auto" label={t("cloud.menu.label", { name: agent.name })} aria-haspopup="menu" aria-expanded={menuAnchor.anchor !== null}
        onClick={(event) => menuAnchor.toggle(event.currentTarget)} icon={<MoreHorizontal size={16} aria-hidden="true" />} />
      {menuAnchor.anchor && <Menu entries={menu.entries} anchor={menuAnchor.anchor} label={t("cloud.menu.label", { name: agent.name })} close={menuAnchor.close} align="end" />}
    </div>}
    <div className="cloud-scroll">
      <div className={turns.length ? "cloud-column py-8" : "cloud-column flex min-h-full flex-col justify-end py-8"}>
        {session?.hasEarlier && <button type="button" className="mb-6 self-center text-xs text-muted hover:text-ink" onClick={() => void loadEarlier(agent.agentId).catch(setProblem)}>{t("cloud.chat.earlier")}</button>}
        {!turns.length ? <div className="pb-6" data-testid="cloud-empty">
          <h1 className="text-title font-semibold tracking-[-0.02em]">{agent.name}</h1>
          {!session?.loaded && <p className="mt-1 text-body text-muted" role="status">{t("cloud.chat.loading")}</p>}
        </div> : <div className="space-y-10">{turns.map((entry, index) => {
          const { turn, unsupported } = turnOf(entry, index);
          return <div key={turn.id} data-cloud-run={turn.id}>
            <TurnView turn={turn} running={entry.run.live} openPath={(path) => openCloudFiles(agent.agentId, path)} filePath={(path) => workspacePath(path, agent.workspaceRoot)} answer={(value) => { setPrompt(value); composer.current?.focus(); }} modelName={modelName}
              latest={index === turns.length - 1 && !running} models={[]} retry={() => void send(entry.run.prompt)} switchModel={() => {}} openCredits={() => void window.desktop.openCredits()} />
            {/* The files the turn wrote, outside the folded steps, as local turns show them; each opens Files at it. */}
            {!entry.run.live && <div className="mt-4"><TurnFiles turn={turn} previous={index > 0 ? turnOf(turns[index - 1]!, index - 1).turn : undefined}
              conversationId={agent.agentId} open={(path) => openCloudFiles(agent.agentId, path)} normalizePath={(path) => workspacePath(path, agent.workspaceRoot)} /></div>}
            {unsupported > 0 && <p className="mt-3 text-xs text-muted" data-testid="cloud-unsupported">{t("cloud.chat.unsupported", { count: unsupported })}</p>}
          </div>;
        })}</div>}
        <div ref={bottom} />
      </div>
    </div>
    <div className="cloud-foot">
      {wakeSince !== null && now - wakeSince < WAKE_GIVE_UP_MS && <WakeBar since={wakeSince} />}
      {wakeSince !== null && now - wakeSince >= WAKE_GIVE_UP_MS && !shown
        && <ProblemLine error={new CloudError({ code: "waking_slow", status: 0, message: t("cloud.chat.wakingSlow") })} retry={() => { setWakeSince(Date.now()); void loadCloud(true); void openSession(agent.agentId); }} />}
      {shown && <ProblemLine error={shown} dismiss={shown === credits ? undefined : () => setProblem(null)} turnOn={turnOn}
        retry={() => { setProblem(null); void loadCloud(true); void openSession(agent.agentId); }} />}
      <ChatComposer inputRef={composer} value={prompt} onChange={setPrompt} running={running} placeholder={placeholder} testId="cloud-composer"
        onSubmit={() => void (running ? steer() : send())} onStop={stop}
        sendDisabled={!prompt.trim() || sending || agent.desired === "stopped"}
        runningAction={<IconButton size={32} className="composer-send" label={t("chatui.composer.steerHint")} title={t("chatui.composer.sendsSteer")} disabled={!prompt.trim()} onClick={() => void steer()}
          icon={<ArrowUp aria-hidden size={16} strokeWidth={2.2} />} />}
        status={<span className="sr-only">{running ? t("cloud.chat.working") : cloudStateWord(state)}</span>} />
    </div>
    {menu.dialogs}
    {/* Crew shows Files in the bot's panel; the classic app in a sheet over the chat. */}
    {bar && files?.agentId === agent.agentId && filesOpen === files.at && <UiDialog title={t("cloud.files.title", { name: agent.name })} width="wide" onClose={() => setFilesOpen(null)}>
      <CloudFiles key={files.at} agentId={agent.agentId} initialPath={files.path} />
    </UiDialog>}
  </div>;
}
