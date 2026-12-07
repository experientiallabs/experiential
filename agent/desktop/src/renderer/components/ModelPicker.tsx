import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import { Check, ChevronDown, Layers, Search } from "lucide-react";
import type { DesktopModel } from "../../shared.js";

const categories = ["All", "Promotional", "Reasoning", "Vision"] as const;
type Category = typeof categories[number];
const tokens = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });

function promotional(model: DesktopModel): boolean {
  return model.id.endsWith(":free");
}

function details(model: DesktopModel): string {
  return [model.reasoning && "Reasoning", model.vision && "Vision",
    model.contextWindow && `${tokens.format(model.contextWindow)} context`].filter(Boolean).join(" · ");
}

export function ModelPicker({ models, value, onChange, disabled }: {
  models: DesktopModel[]; value: string; onChange: (id: string) => void; disabled: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<Category>("All");
  const [active, setActive] = useState(0);
  const container = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const resultsId = useId();
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const matches = !open || disabled ? [] : models.filter((model) => {
    if (category === "Promotional" && !promotional(model)) return false;
    if (category === "Reasoning" && !model.reasoning) return false;
    if (category === "Vision" && !model.vision) return false;
    const text = `${model.id} ${details(model)} ${promotional(model) ? "promotional free" : ""}`.toLowerCase();
    return words.every((word) => text.includes(word));
  });
  const promos = matches.filter(promotional);
  const results = [...promos, ...matches.filter((model) => !promotional(model))];
  const index = Math.min(active, results.length - 1);
  const visible = open && !disabled && models.length > 0;
  useEffect(() => {
    if (!visible) { setOpen(false); return; }
    search.current?.focus();
    function outside(event: PointerEvent) {
      if (!container.current?.contains(event.target as Node)) setOpen(false);
    }
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, [visible]);
  function close() { setOpen(false); trigger.current?.focus(); }
  function choose(id: string) { onChange(id); close(); }
  function keyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing) return;
    if (event.key === "Enter") {
      event.preventDefault();
      const picked = results[index];
      if (picked) choose(picked.id);
    } else if (results.length && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
      event.preventDefault();
      const next = (index + (event.key === "ArrowDown" ? 1 : -1) + results.length) % results.length;
      setActive(next);
      document.getElementById(`${resultsId}-${next}`)?.scrollIntoView({ block: "nearest" });
    }
  }
  return <div ref={container} className="model-picker" onBlur={(event) => {
    if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
  }} onKeyDown={(event) => { if (event.key === "Escape" && visible) { event.preventDefault(); close(); } }}>
    <button ref={trigger} className="model-trigger" type="button" aria-label={`Choose model, ${value || "no models available"}`}
      aria-haspopup="dialog" aria-expanded={visible} disabled={disabled || !models.length} onClick={() => {
        if (visible) { close(); return; }
        setQuery(""); setCategory("All");
        const ordered = [...models.filter(promotional), ...models.filter((model) => !promotional(model))];
        setActive(Math.max(0, ordered.findIndex((model) => model.id === value))); setOpen(true);
      }}>
      <Layers size={14} /><span>{value || "No models available"}</span><ChevronDown size={12} />
    </button>
    {visible && <div role="dialog" aria-label="Choose a model" className="model-popover">
      <div className="model-search"><Search size={16} /><input ref={search} role="combobox" aria-label="Search models"
        aria-autocomplete="list" aria-expanded="true" aria-controls={resultsId} aria-activedescendant={index >= 0 ? `${resultsId}-${index}` : undefined}
        placeholder="Search models…" value={query} onChange={(event) => { setQuery(event.target.value); setActive(0); }} onKeyDown={keyDown} /></div>
      <div role="group" aria-label="Filter models" className="model-filters">
        {categories.map((name) => <button type="button" key={name} aria-pressed={category === name}
          onClick={() => { setCategory(name); setActive(0); search.current?.focus(); }}>{name}</button>)}
      </div>
      <div id={resultsId} role="listbox" aria-label="Available models" className="model-results">
        {results.map((model, position) => {
          const promo = promotional(model);
          const meta = details(model);
          return <div key={model.id} role="presentation">
            {(position === 0 || position === promos.length) && <div className="model-section" aria-hidden="true">{promo ? "Promotional" : "Models"}</div>}
            <button id={`${resultsId}-${position}`} type="button" role="option" aria-label={model.id} aria-selected={model.id === value} tabIndex={-1}
              className={`model-option ${index === position ? "active" : ""}`} onMouseDown={(event) => event.preventDefault()} onClick={() => choose(model.id)}>
              <span className="model-info"><span className="model-name">{promo ? model.id.slice(0, -5) : model.id}{promo && <small>Free</small>}</span>
                {meta && <span className="model-details">{meta}</span>}</span>
              {model.id === value && <Check size={15} className="shrink-0 text-accent" />}
            </button>
          </div>;
        })}
      </div>
      {!results.length && <p role="status" className="model-empty">No matching models</p>}
    </div>}
  </div>;
}
