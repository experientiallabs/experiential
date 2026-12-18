import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode, type RefObject } from "react";
import { ArrowLeft, ArrowRight, Plus, RotateCw, X } from "lucide-react";
import type { PanelState, TabView } from "../../../main/crew/browser/api.js";

/** The browser's tabs: arrow keys move between them, Delete closes one, the last tab cannot close. */
export function TabStrip({ tabs, select, close, add, disabled }: { tabs: TabView[]; select: (id: string) => void; close: (id: string) => void; add: () => void; disabled: boolean }) {
  const strip = useRef<HTMLDivElement>(null);
  const keys = (event: KeyboardEvent, index: number) => {
    const by = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
    if (by) {
      event.preventDefault();
      const next = tabs[(index + by + tabs.length) % tabs.length]!;
      strip.current?.querySelector<HTMLElement>(`[data-tab="${next.id}"]`)?.focus();
      select(next.id);
    } else if ((event.key === "Delete" || event.key === "Backspace") && tabs.length > 1) { event.preventDefault(); close(tabs[index]!.id); }
  };
  return <div className="bb-tabs">
    <div ref={strip} className="bb-tab-list" role="tablist" aria-label="Browser tabs">
      {tabs.map((tab, index) => <div key={tab.id} className="bb-tab" data-active={tab.active || undefined}>
        <button type="button" role="tab" data-tab={tab.id} aria-selected={tab.active} tabIndex={tab.active ? 0 : -1} title={tab.url || tab.title}
          disabled={disabled} onClick={() => select(tab.id)} onKeyDown={(event) => keys(event, index)}>
          <span className="truncate">{tab.loading && !tab.title ? "Loading..." : tab.title || "New tab"}</span>
        </button>
        {tabs.length > 1 && <button type="button" className="bb-tab-close" aria-label={`Close ${tab.title || "New tab"}`} tabIndex={-1} disabled={disabled} onClick={() => close(tab.id)}><X size={11} /></button>}
      </div>)}
    </div>
    <button type="button" className="icon-button bb-tool" aria-label="New tab" title="New tab" disabled={disabled} onClick={add}><Plus size={14} /></button>
  </div>;
}

/** Back, forward, reload and the address bar. Escape puts back the page's address. */
export function AddressRow({ state, inputRef, go, history, disabled, children }: {
  state: PanelState | null; inputRef: RefObject<HTMLInputElement | null>; go: (text: string) => Promise<void>;
  history: (action: "back" | "forward" | "reload" | "stop") => void; disabled: boolean; children?: ReactNode;
}) {
  const active = state?.tabs.find((tab) => tab.active);
  const [text, setText] = useState("");
  const [editing, setEditing] = useState(false);
  const [problem, setProblem] = useState("");
  // Not editing, the address reads without its scheme, which the narrow panel cannot spare.
  const shown = (url: string | undefined) => url ? url.replace(/^https?:\/\//, "").replace(/\/$/, "") : "";
  useEffect(() => { if (editing) inputRef.current?.select(); }, [editing, inputRef]);
  async function submit() {
    if (!text.trim()) { setProblem("Enter a web address or something to search for."); return; }
    setProblem("");
    try { await go(text); setEditing(false); inputRef.current?.blur(); } catch (error) { setProblem((error as Error).message); }
  }
  return <>
    <div className="bb-address-row">
      <button type="button" className="icon-button bb-tool" aria-label="Back" title="Back" disabled={disabled} onClick={() => history("back")}><ArrowLeft size={14} /></button>
      <button type="button" className="icon-button bb-tool" aria-label="Forward" title="Forward" disabled={disabled} onClick={() => history("forward")}><ArrowRight size={14} /></button>
      <button type="button" className="icon-button bb-tool" aria-label={active?.loading ? "Loading, reload page" : "Reload page"} title="Reload" disabled={disabled} onClick={() => history("reload")}>
        <RotateCw size={13} className={active?.loading ? "bb-spin" : undefined} />
      </button>
      <form className="bb-address" onSubmit={(event) => { event.preventDefault(); void submit(); }}>
        <input ref={inputRef} aria-label="Search or enter address" placeholder="Search or enter address" spellCheck={false} disabled={disabled} value={editing ? text : shown(active?.url)}
          onFocus={() => { if (!editing) { setText(active?.url ?? ""); setEditing(true); } }} onBlur={() => setEditing(false)}
          onChange={(event) => { setText(event.target.value); setProblem(""); }}
          onKeyDown={(event) => { if (event.key === "Escape") { event.preventDefault(); setProblem(""); event.currentTarget.blur(); } }} />
      </form>
      {children}
    </div>
    {problem && <p role="alert" className="bb-problem">{problem}</p>}
  </>;
}
