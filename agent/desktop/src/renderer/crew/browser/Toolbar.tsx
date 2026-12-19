import { useEffect, useState, type ReactNode, type RefObject } from "react";
import { IconButton, Select } from "../../ui/index.js";
import { ArrowLeft, ArrowRight, Plus, RotateCw, X } from "lucide-react";
import type { PanelState, TabView } from "../../../main/crew/browser/api.js";
import { useT } from "../locales/use-locale.js";

/** The browser's tabs as one dropdown, with New tab and Close tab beside it (the last tab cannot close), then the view controls. */
export function TabStrip({ tabs, select, close, add, disabled, children }: { tabs: TabView[]; select: (id: string) => void; close: (id: string) => void; add: () => void; disabled: boolean; children?: ReactNode }) {
  const t = useT();
  const active = tabs.find((tab) => tab.active) ?? tabs[0];
  const title = (tab: TabView) => tab.loading && !tab.title ? t("browser.loading") : tab.title || t("browser.newTab");
  return <div className="bb-tabs">
    <Select variant="chip" className="bb-tab-select" label={t("browser.toolbar.tabs")} value={active?.id ?? null} disabled={disabled || !tabs.length}
      placeholder={t("browser.newTab")} onChange={select} options={tabs.map((tab) => ({ value: tab.id, label: title(tab) }))} />
    <span className="flex-1" />
    {tabs.length > 1 && active && <IconButton size={24} label={t("browser.toolbar.closeTab", { title: title(active) })} icon={<X size={13} />} disabled={disabled} onClick={() => close(active.id)} />}
    <IconButton size={24} label={t("browser.newTab")} icon={<Plus size={14} />} disabled={disabled} onClick={add} />
    {children}
  </div>;
}

/** Back, forward, reload and the address bar across the panel. Escape puts back the page's address. */
export function AddressRow({ state, inputRef, go, history, disabled }: {
  state: PanelState | null; inputRef: RefObject<HTMLInputElement | null>; go: (text: string) => Promise<void>;
  history: (action: "back" | "forward" | "reload" | "stop") => void; disabled: boolean;
}) {
  const t = useT();
  const active = state?.tabs.find((tab) => tab.active);
  const [text, setText] = useState("");
  const [editing, setEditing] = useState(false);
  const [problem, setProblem] = useState("");
  // Not editing, the address reads without its scheme, which the narrow panel cannot spare.
  const shown = (url: string | undefined) => url ? url.replace(/^https?:\/\//, "").replace(/\/$/, "") : "";
  useEffect(() => { if (editing) inputRef.current?.select(); }, [editing, inputRef]);
  async function submit() {
    if (!text.trim()) { setProblem(t("browser.toolbar.empty")); return; }
    setProblem("");
    try { await go(text); setEditing(false); inputRef.current?.blur(); } catch (error) { setProblem((error as Error).message); }
  }
  return <>
    <div className="bb-address-row">
      <IconButton label={t("browser.toolbar.back")} icon={<ArrowLeft size={14} />} disabled={disabled} onClick={() => history("back")} />
      <IconButton label={t("browser.toolbar.forward")} icon={<ArrowRight size={14} />} disabled={disabled} onClick={() => history("forward")} />
      <IconButton label={active?.loading ? t("browser.toolbar.reloading") : t("browser.toolbar.reloadPage")} title={t("browser.toolbar.reload")} icon={<RotateCw size={13} className={active?.loading ? "bb-spin" : undefined} />} disabled={disabled} onClick={() => history("reload")} />
      <form className="bb-address" onSubmit={(event) => { event.preventDefault(); void submit(); }}>
        <input ref={inputRef} aria-label={t("browser.toolbar.address")} placeholder={t("browser.toolbar.address")} spellCheck={false} disabled={disabled} value={editing ? text : shown(active?.url)}
          onFocus={() => { if (!editing) { setText(active?.url ?? ""); setEditing(true); } }} onBlur={() => setEditing(false)}
          onChange={(event) => { setText(event.target.value); setProblem(""); }}
          onKeyDown={(event) => { if (event.key === "Escape") { event.preventDefault(); setProblem(""); event.currentTarget.blur(); } }} />
      </form>
    </div>
    {problem && <p role="alert" className="bb-problem">{problem}</p>}
  </>;
}
