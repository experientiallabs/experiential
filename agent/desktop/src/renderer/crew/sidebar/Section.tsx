import { useEffect, useState, type ReactNode } from "react";
import { ChevronRight, Plus } from "lucide-react";

const COLLAPSED_KEY = "crew.sidebar.collapsed";
function loadCollapsed(): Set<string> {
  try { return new Set(JSON.parse(localStorage.getItem(COLLAPSED_KEY) ?? "[]") as string[]); } catch { return new Set(); }
}
const listeners = new Set<() => void>();
let collapsed = loadCollapsed();

/** Whether a section is folded, kept across launches (this device only), and its toggle. */
export function useCollapsed(id: string | undefined): [boolean, (folded: boolean) => void] {
  const [, render] = useState(0);
  useEffect(() => { const listener = () => render((count) => count + 1); listeners.add(listener); return () => { listeners.delete(listener); }; }, []);
  const set = (folded: boolean) => {
    if (!id) return;
    collapsed = new Set(collapsed);
    if (folded) collapsed.add(id); else collapsed.delete(id);
    try { localStorage.setItem(COLLAPSED_KEY, JSON.stringify([...collapsed])); } catch { /* kept for this session only */ }
    for (const listener of listeners) listener();
  };
  return [!!id && collapsed.has(id), set];
}

/**
 * A titled sidebar group with an add button, the shape of Bots and Channels; feature sections may use
 * it. With `collapse`, the title folds the group: folded, it says in one muted label what is going on
 * inside (`mark`, such as "1 working") and offers a chip that opens it (`chip`, "Queued · 1").
 */
export function Section({ title, add, addLabel, collapse, children }: {
  title: string; add?: () => void; addLabel?: string;
  collapse?: { id: string; mark?: string; chip?: string };
  children: ReactNode;
}) {
  const [folded, setFolded] = useCollapsed(collapse?.id);
  const mark = folded ? collapse?.mark : undefined;
  return <section className="crew-section" aria-label={title} data-folded={folded || undefined}>
    <div className="sidebar-group-heading">
      {collapse
        ? <h2 className="ps-2"><button type="button" className="crew-section-toggle" aria-expanded={!folded} aria-label={mark ? `${title}, ${mark}` : title} onClick={() => setFolded(!folded)}>
          <span>{title}</span><ChevronRight size={12} aria-hidden="true" data-open={!folded || undefined} />{mark && <span className="crew-section-mark">{mark}</span>}
        </button></h2>
        : <h2 className="ps-2">{title}</h2>}
      {add && <button className="icon-button" aria-label={addLabel} title={addLabel} onClick={() => add()}><Plus size={15} /></button>}
    </div>
    {folded
      ? collapse?.chip && <button type="button" className="crew-section-chip" onClick={() => setFolded(false)}>{collapse.chip}</button>
      : <div className="flex flex-col gap-0.5">{children}</div>}
  </section>;
}
