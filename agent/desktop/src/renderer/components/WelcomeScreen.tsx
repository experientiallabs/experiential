import { ArrowUpRight, LoaderCircle } from "lucide-react";
import { BrandMark } from "./BrandMark.js";
import { useT } from "../crew/locales/use-locale.js";

export function WelcomeScreen({ checking, signingIn, problem, signIn, cancel, retry, reset, crew }: {
  /** Crew speaks to people who never write code: what signing in is for, and that a new account starts there too. */
  crew?: boolean;
  /** Offered when the saved sign-in cannot be unlocked: forgets it, so signing in starts clean. */
  reset?: () => void;
  checking: boolean;
  signingIn: boolean;
  problem: string | null;
  signIn: () => void;
  cancel: () => void;
  retry: () => void;
}) {
  const t = useT();
  return <section className="flex min-h-0 flex-1 items-center justify-center overflow-auto px-8 py-12">
    <div className="w-full max-w-[420px]">
      <BrandMark className="mb-8 h-12 w-12" />
      <h1 className="text-title font-semibold tracking-[-0.02em]">{checking ? t("classic.welcome.connecting") : problem ? t("classic.welcome.unavailable") : t("classic.welcome.signIn")}</h1>
      <p className="mb-7 mt-3 text-sm leading-6 text-muted">{crew ? t("onboard.signIn.crewLede") : t("classic.welcome.lede")}</p>
      {!checking && problem && <p role="alert" className="mb-5 break-words rounded-control border border-danger/20 p-3 text-sm leading-5 text-danger">{problem}</p>}
      {checking ? <p role="status" className="flex items-center gap-2 text-sm text-muted"><LoaderCircle size={15} className="animate-spin" />{t("classic.welcome.checking")}</p> : signingIn ? <>
        <p role="status" className="mb-4 flex items-center gap-2 text-sm text-muted"><LoaderCircle size={15} className="animate-spin" />{t("classic.app.finishSignIn")}</p>
        <button className="button" onClick={cancel}>{t("common.cancel")}</button>
      </> : <div className="space-y-2">
        {problem && <button className="button primary w-full" onClick={retry}>{t("classic.welcome.retry")}</button>}
        {problem && reset && <button className="button w-full" onClick={reset}>{t("models.resetSignIn")}</button>}
        <button className={`button w-full ${problem ? "" : "primary"}`} onClick={signIn}>{t("classic.welcome.signInWith")}<ArrowUpRight size={16} /></button>
      </div>}
    </div>
  </section>;
}
