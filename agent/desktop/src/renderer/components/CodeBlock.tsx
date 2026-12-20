import { useEffect, useState } from "react";

export function CodeBlock({ code, language }: { code: string; language: string; flush?: boolean }) {
  const [label, setLabel] = useState("Copy");
  useEffect(() => {
    if (label === "Copy") return;
    const timer = setTimeout(() => setLabel("Copy"), 2000);
    return () => clearTimeout(timer);
  }, [label]);
  return <div className="my-3 overflow-hidden rounded-surface border border-line bg-surface-subtle">
    <div className="flex items-center justify-between border-b border-line px-4 py-2 text-xs text-muted">
      <span>{language}</span>
      <button type="button" onClick={() => { void window.desktop.copyText(code).then(() => setLabel("Copied"), () => setLabel("Could not copy")); }}>{label}</button>
    </div>
    <pre className="overflow-x-auto p-4 text-[13px] leading-6"><code>{code}</code></pre>
  </div>;
}
