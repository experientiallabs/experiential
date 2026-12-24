import { useEffect, useState, type DragEvent } from "react";
import type { ApplyResult, Choice, DetectedSource, SetupPlan } from "../../../main/setup/types.js";
import { Button, Dialog } from "../../ui/index.js";
import { useT } from "../../crew/locales/use-locale.js";
import { openSettings } from "../SettingsDialog.js";
import { AskAi, droppedFile } from "./AskAi.js";
import { initialChoices, Review } from "./Review.js";
import { StartList, type StartChoice } from "./StartList.js";

type Screen =
  | { kind: "start" }
  | { kind: "ask"; bot?: string }
  | { kind: "review"; plan: SetupPlan }
  | { kind: "done"; result: ApplyResult };

const messageOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/**
 * The setup screen, the same in the classic app and Crew: "How do you want to start?", then a prompt
 * for an assistant or a file or a found tool, the review, and what came in. Nothing is written before
 * Import. `fresh` offers Start fresh (the first run); `onFresh` takes it from there.
 */
export function SetupFlow({ crew = false, fresh, onFresh, onClose, onDone, onImported, openBot, closeLabel }: {
  /** Crew keeps bots, memory and automations too; the classic app's counts leave them out. */
  crew?: boolean;
  fresh: boolean;
  onFresh?(): void;
  /** Closes the screen: Skip, the close button, or Done when there is no `onDone`. */
  onClose(): void;
  /** Done (or Continue) after an import; the first run goes on to its next step. */
  onDone?(): void;
  /** After an import applied (Crew unlocks what came in and refreshes its roster). */
  onImported?(result: ApplyResult): void | Promise<void>;
  /** Opens a bot that came in (Crew). */
  openBot?(id: string): void;
  closeLabel?: string;
}) {
  const t = useT();
  const [screen, setScreen] = useState<Screen>({ kind: "start" });
  const [detected, setDetected] = useState<DetectedSource[] | null>(null);
  const [answer, setAnswer] = useState("");
  const [choices, setChoices] = useState<Record<string, Choice>>({});
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  // Found sources already brought in this time, and the one under review, so Done can offer the rest.
  const [brought, setBrought] = useState<string[]>([]);
  const [reviewing, setReviewing] = useState<string | null>(null);
  useEffect(() => { void window.desktop.setup.detect().then(setDetected, () => setDetected([])); }, []);

  async function run<T>(action: () => Promise<T>): Promise<T | undefined> {
    setBusy(true); setProblem("");
    try { return await action(); }
    catch (error) { setProblem(messageOf(error)); return undefined; }
    finally { setBusy(false); }
  }
  const review = (plan: SetupPlan | null | undefined) => {
    if (!plan) return;
    setChoices(initialChoices(plan));
    setScreen({ kind: "review", plan });
  };
  async function choose(choice: StartChoice) {
    switch (choice.kind) {
      case "fresh": onFresh?.(); return;
      case "ai": setReviewing(null); setAnswer(""); setScreen({ kind: "ask" }); return;
      case "askBot": setReviewing(null); setAnswer(""); setScreen({ kind: "ask", bot: choice.name }); return;
      case "detected": setReviewing(choice.id); review(await run(() => window.desktop.setup.planDetected(choice.id))); return;
      case "file": setReviewing(null); review(await run(() => window.desktop.setup.chooseFile())); return;
      case "folder": setReviewing(null); review(await run(() => window.desktop.setup.chooseFolder())); return;
    }
  }
  async function dropped(file: { name: string; bytes: Uint8Array }) { review(await run(() => window.desktop.setup.planBytes(file.name, file.bytes))); }
  async function apply(plan: SetupPlan) {
    const result = await run(() => window.desktop.setup.apply({ token: plan.token, choices }));
    if (!result) return;
    await onImported?.(result);
    if (reviewing) setBrought((current) => [...current, reviewing]);
    setScreen({ kind: "done", result });
  }
  async function dropOnStart(event: DragEvent) {
    event.preventDefault();
    const file = await droppedFile(event);
    if (file) await dropped(file);
  }

  const title = screen.kind === "start" ? (fresh ? t("setup.start.title") : t("setup.start.importTitle"))
    : screen.kind === "ask" ? (screen.bot ? t("setup.ai.botTitle", { name: screen.bot }) : t("setup.ai.title"))
    : screen.kind === "review" ? t("setup.review.title") : t("setup.done.title");
  const back = screen.kind === "ask" || screen.kind === "review"
    ? <Button onClick={() => { setProblem(""); setScreen({ kind: "start" }); }} disabled={busy}>{t("common.back")}</Button> : null;
  const footer = screen.kind === "start"
    ? <><span className="flex-1" /><Button onClick={onClose} data-action="skip">{t("setup.start.skip")}</Button></>
    : screen.kind === "ask"
    ? <>{back}<span className="flex-1" /><Button variant="primary" disabled={busy || !answer.trim()} onClick={() => void run(() => window.desktop.setup.planText(answer)).then(review)}>{t("setup.ai.review")}</Button></>
    : screen.kind === "review"
    ? <>{back}<span className="flex-1" /><Button variant="primary" disabled={busy || !Object.values(choices).some((choice) => choice !== "skip")} onClick={() => void apply(screen.plan)}>
      {busy ? t("setup.review.importing") : t("setup.review.import")}</Button></>
    : <><span className="flex-1" />
      {screen.result.firstBot && openBot && <Button onClick={() => { openBot(screen.result.firstBot!); (onDone ?? onClose)(); }}>
        {t("setup.done.open", { name: screen.result.added.find((entry) => entry.group === "bots")?.name ?? "" })}</Button>}
      <Button variant="primary" onClick={onDone ?? onClose}>{fresh ? t("setup.done.continue") : t("setup.done.finish")}</Button></>;

  return <Dialog title={title} width={screen.kind === "review" || screen.kind === "ask" ? "wide" : "form"} className="setup-dialog" closeLabel={closeLabel} onClose={onClose} dirty={screen.kind !== "start"} footer={footer}>
    <div onDragOver={(event) => { if (screen.kind === "start") event.preventDefault(); }} onDrop={(event) => { if (screen.kind === "start") void dropOnStart(event); }}>
      {screen.kind === "start" && <StartList detected={detected} fresh={fresh} crew={crew} choose={(choice) => void choose(choice)} />}
      {screen.kind === "ask" && <AskAi bot={screen.bot} answer={answer} setAnswer={setAnswer} dropped={(file) => void dropped(file)} />}
      {screen.kind === "review" && <Review plan={screen.plan} choices={choices} setChoices={setChoices} />}
      {screen.kind === "done" && <Done result={screen.result} />}
      {/* Several tools on this computer: the next one is one click from here, not a trip to Settings. */}
      {screen.kind === "done" && <StartList detected={(detected ?? []).filter((entry) => entry.source.kind === "tool" && !brought.includes(entry.id) && entry.id !== reviewing)}
        fresh={false} crew={crew} only="found" choose={(choice) => void choose(choice)} />}
      {problem && <p role="alert" className="setup-problem">{problem}</p>}
    </div>
  </Dialog>;
}

/** What came in, and the connectors that need a sign-in or a key, each with Connect. */
function Done({ result }: { result: ApplyResult }) {
  const t = useT();
  const [connecting, setConnecting] = useState<string | null>(null);
  async function connect(id: string) {
    const status = (await window.desktop.connectors()).find((entry) => entry.id === id);
    // A directory connector signs in at once; a custom server needs its key in its settings.
    if (!status || status.custom) { openSettings("connectors"); return; }
    setConnecting(id);
    try { await window.desktop.connect(id); } catch { openSettings("connectors"); } finally { setConnecting(null); }
  }
  const added = result.added.length + result.replaced.length;
  return <div className="setup-done">
    <p className="setup-line" data-result="added">{t("setup.done.added", { count: added })}</p>
    {result.skipped.length > 0 && <>
      <p className="setup-line" data-result="skipped">{t("setup.done.notAdded", { count: result.skipped.length })}</p>
      {result.skipped.slice(0, 6).map((entry) => <p key={`${entry.group}:${entry.name}`} className="setup-line">{entry.name}: {entry.reason}</p>)}
    </>}
    {result.needsSignIn.map((entry) => <div key={entry.id} className="setup-connect">
      <span>{entry.name}</span>
      <Button size="sm" disabled={connecting === entry.id} onClick={() => void connect(entry.id)}>{t("setup.done.connect")}</Button>
    </div>)}
  </div>;
}
