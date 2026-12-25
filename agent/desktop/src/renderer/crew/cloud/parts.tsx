/** Small shared pieces of cloud sessions: the cloud mark with its state, the one-line problem, time words. */
import { Cloud, X } from "lucide-react";
import type { CloudAgent } from "../../../cloud-types.js";
import { Button } from "../../ui/index.js";
import { currentLocale, t, useT } from "../locales/use-locale.js";
import { cloudProblem, cloudState, cloudStateWord, type CloudFix } from "./model.js";
import type { CloudError } from "./store.js";

/** "Tue 24 Dec, 08:00" in the window's language and the computer's zone. */
export function whenText(iso: string | null | undefined): string {
  if (!iso) return "";
  const at = Date.parse(iso);
  if (Number.isNaN(at)) return iso;
  return new Intl.DateTimeFormat(currentLocale(), { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }).format(at);
}

/** "About 2 credits a minute while running", or null while container time is free. */
export function priceLine(credits: number | null | undefined): string | null {
  if (!credits || credits <= 0) return null;
  return t("cloud.price.perMinute", { credits: new Intl.NumberFormat(currentLocale(), { maximumFractionDigits: 2 }).format(credits) });
}
/** "Sleeps after 5 minutes idle" from the platform's idle stop, or null when unknown. */
export function idleLine(seconds: number | null | undefined): string | null {
  if (!seconds || seconds <= 0) return null;
  return t("cloud.idle.sleeps", { count: Math.max(1, Math.round(seconds / 60)) });
}

/** The small cloud mark, with the machine's state as its accessible name (and as text when `word`). */
export function CloudMark({ agent, word = false, size = 12 }: { agent: CloudAgent; word?: boolean; size?: number }) {
  const t = useT();
  const state = cloudState(agent);
  const label = t("cloud.mark.label", { state: cloudStateWord(state) });
  return <span className="cloud-mark" data-cloud-state={state} role="img" aria-label={label} title={label}>
    <Cloud size={size} aria-hidden="true" strokeWidth={2} />
    {word && <span className="cloud-mark-word" aria-hidden="true">{cloudStateWord(state)}</span>}
  </span>;
}

/** Runs a problem's fix. `turnOn` and `pickModel` belong to the view that shows the line. */
export function runFix(fix: CloudFix, extra: { retry?(): void; turnOn?(): void; pickModel?(): void } = {}): void {
  switch (fix) {
    case "buyCredits": void window.desktop.openCredits(); return;
    case "signIn": void window.desktop.login().catch(() => {}); return;
    case "retry": extra.retry?.(); return;
    case "turnOn": extra.turnOn?.(); return;
    case "pickModel": extra.pickModel?.(); return;
    case "verify": void window.desktop.cloud.openVerification(); return;
    case null: return;
  }
}

const FIX_WORD: Record<Exclude<CloudFix, null>, string> = {
  buyCredits: "cloud.fix.buyCredits", verify: "cloud.verify.action", signIn: "cloud.fix.signIn", retry: "cloud.fix.retry", turnOn: "cloud.fix.turnOn", pickModel: "cloud.fix.pickModel",
};

/** One line saying what went wrong and the one thing to do about it. */
export function ProblemLine({ error, dismiss, retry, turnOn, pickModel }: { error: CloudError; dismiss?(): void; retry?(): void; turnOn?(): void; pickModel?(): void }) {
  const t = useT();
  const problem = cloudProblem(error.failure);
  const fix = problem.fix && (problem.fix !== "retry" || retry) && (problem.fix !== "turnOn" || turnOn) && (problem.fix !== "pickModel" || pickModel) ? problem.fix : null;
  return <div role="alert" className="cloud-problem" data-cloud-problem={error.code}>
    <span className="min-w-0 flex-1">{problem.text}</span>
    {fix && <Button size="sm" variant="ghost" onClick={() => runFix(fix, { retry, turnOn, pickModel })}>{t(FIX_WORD[fix])}</Button>}
    {dismiss && <button type="button" className="icon-button" aria-label={t("cloud.problem.dismiss")} onClick={dismiss}><X size={14} aria-hidden="true" /></button>}
  </div>;
}
