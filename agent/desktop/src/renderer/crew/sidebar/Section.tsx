import type { ReactNode } from "react";
import { Plus } from "lucide-react";

/** A titled sidebar group with an add button, the shape of Bots and Channels; feature sections may use it. */
export function Section({ title, add, addLabel, children }: { title: string; add?: () => void; addLabel?: string; children: ReactNode }) {
  return <section className="crew-section" aria-label={title}>
    <div className="sidebar-group-heading"><h2 className="ps-2">{title}</h2>{add && <button className="icon-button" aria-label={addLabel} title={addLabel} onClick={() => add()}><Plus size={15} /></button>}</div>
    <div className="flex flex-col gap-0.5">{children}</div>
  </section>;
}
