import { useEffect, useState } from "react";
import { useT } from "../crew/locales/use-locale.js";

const LABELS = { copy: "classic.code.copy", copied: "classic.code.copied", failed: "classic.code.copyFailed" } as const;

export function CodeBlock({ code, language }: { code: string; language: string; flush?: boolean }) {
  const t = useT();
  const [state, setState] = useState<keyof typeof LABELS>("copy");
  useEffect(() => {
    if (state === "copy") return;
    const timer = setTimeout(() => setState("copy"), 2000);
    return () => clearTimeout(timer);
  }, [state]);
  return <div className="my-3 overflow-hidden rounded-surface border border-line bg-surface-subtle">
    <div className="flex items-center justify-between border-b border-line px-4 py-2 text-xs text-muted">
      <span>{language}</span>
      <button type="button" onClick={() => { void window.desktop.copyText(code).then(() => setState("copied"), () => setState("failed")); }}>{t(LABELS[state])}</button>
    </div>
    <pre className="overflow-x-auto p-4 text-[13px] leading-6"><code>{code}</code></pre>
  </div>;
}
