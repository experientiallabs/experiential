import { ArrowUpRight, LoaderCircle } from "lucide-react";
import { BrandMark } from "./BrandMark.js";

export function WelcomeScreen({ checking, signingIn, problem, signIn, cancel, retry }: {
  checking: boolean;
  signingIn: boolean;
  problem: string | null;
  signIn: () => void;
  cancel: () => void;
  retry: () => void;
}) {
  return <section className="flex min-h-0 flex-1 items-center justify-center overflow-auto px-8 py-12">
    <div className="w-full max-w-[420px]">
      <BrandMark className="mb-8 h-12 w-12" />
      <p className="mono-label mb-3">exp-code</p>
      <h1 className="text-[30px] font-medium tracking-[-0.035em]">{checking ? "Connecting to Experiential" : problem ? "Connection unavailable" : "Sign in to exp-code"}</h1>
      <p className="mb-7 mt-3 text-sm leading-6 text-muted">Use your Experiential models while exp-code reads files, writes code, and runs commands on your computer.</p>
      {!checking && problem && <p role="alert" className="mb-5 break-words rounded-lg border border-danger/20 p-3 text-sm leading-5 text-danger">{problem}</p>}
      {checking ? <p role="status" className="flex items-center gap-2 text-sm text-muted"><LoaderCircle size={15} className="animate-spin" />Checking your connection...</p> : signingIn ? <>
        <p role="status" className="mb-4 flex items-center gap-2 text-sm text-muted"><LoaderCircle size={15} className="animate-spin" />Finish signing in in your browser.</p>
        <button className="button" onClick={cancel}>Cancel</button>
      </> : <div className="space-y-2">
        {problem && <button className="button primary w-full" onClick={retry}>Retry connection</button>}
        <button className={`button w-full ${problem ? "" : "primary"}`} onClick={signIn}>Sign in with Experiential<ArrowUpRight size={16} /></button>
      </div>}
      <div className="mt-7 border-t border-line pt-5 text-xs leading-5 text-muted">
        <p>Models connect through the remote Experiential gateway.</p>
        <p className="mt-1">Your workspace and conversation history stay on this computer. Prompts and context are sent to the gateway.</p>
      </div>
    </div>
  </section>;
}
