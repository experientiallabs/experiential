import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import { Check, ChevronDown, Layers, Search } from "lucide-react";
import { NANO_PER_USD, type TokenPrices } from "../../../../src/gateway/token-prices.js";
import type { DesktopModel } from "../../shared.js";

const tokens = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const dollars = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 4 });
const priceColumns = [["input", "Input"], ["output", "Output"], ["cacheRead", "Cache read"], ["cacheWrite", "Cache write"]] as const;

function price(rates: TokenPrices | undefined, key: keyof TokenPrices): string {
  const nano = rates?.[key];
  return nano === undefined ? "—" : `$${dollars.format(nano / NANO_PER_USD)}`;
}

export function ModelPicker({ models, value, onChange, disabled }: {
  models: DesktopModel[]; value: string; onChange: (id: string) => void; disabled: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [catalog, setCatalog] = useState<DesktopModel[] | null>(null);
  const [active, setActive] = useState(0);
  const container = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const resultsId = useId();
  const visible = open && !disabled && models.length > 0;
  useEffect(() => {
    if (!visible) { setOpen(false); return; }
    let current = true;
    search.current?.focus();
    setCatalog(null);
    void window.desktop.modelCatalog().then((rows) => { if (current) setCatalog(rows); },
      () => { if (current) setCatalog(models); });
    function outside(event: PointerEvent) {
      if (!container.current?.contains(event.target as Node)) setOpen(false);
    }
    document.addEventListener("pointerdown", outside);
    return () => { current = false; document.removeEventListener("pointerdown", outside); };
  }, [visible, models]);

  const rows = visible && catalog ? catalog : [];
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const matches = rows.filter((model) => {
    const text = `${model.id} ${model.promotion ? "promotional " + model.promotion : ""}`.toLowerCase();
    return words.every((word) => text.includes(word));
  });
  const promoted = matches.filter((model) => model.promotion);
  const other = matches.filter((model) => !model.promotion);
  const groups = [{ label: "Promotional", rows: promoted, start: 0 }, { label: "Models", rows: other, start: promoted.length }];
  const index = Math.min(active, matches.length - 1);
  const hasWrite = rows.some((model) => model.prices?.cacheWrite !== undefined);
  const columns = hasWrite ? priceColumns : priceColumns.slice(0, 3);
  function close() { setOpen(false); trigger.current?.focus(); }
  function choose(id: string) { onChange(id); close(); }
  function keyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing || !matches.length) return;
    if (event.key === "Enter") {
      event.preventDefault();
      const picked = index < promoted.length ? promoted[index] : other[index - promoted.length];
      if (picked) choose(picked.id);
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const next = (index + (event.key === "ArrowDown" ? 1 : -1) + matches.length) % matches.length;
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
        setCatalog(null); setQuery(""); setActive(0); setOpen(true);
      }}>
      <Layers size={14} /><span>{value || "No models available"}</span><ChevronDown size={12} />
    </button>
    {visible && <div role="dialog" aria-label="Choose a model" className={`model-popover ${hasWrite ? "with-cache-write" : ""}`}>
      <div className="model-search"><Search size={16} /><input ref={search} role="combobox" aria-label="Search models"
        aria-autocomplete="list" aria-expanded="true" aria-controls={resultsId} aria-activedescendant={index >= 0 ? `${resultsId}-${index}` : undefined}
        placeholder="Search models…" value={query} onChange={(event) => { setQuery(event.target.value); setActive(0); list.current?.scrollTo(0, 0); }} onKeyDown={keyDown} /></div>
      <div className="model-price-header" aria-hidden="true">
        <span>USD / 1M tokens</span>
        <div className="model-metrics"><span>Context</span>{columns.map(([key, label]) => <span key={key}>{label}</span>)}</div>
      </div>
      <div ref={list} id={resultsId} role="listbox" aria-label="Available models" aria-busy={catalog === null} className="model-results">
        {groups.map((group) => group.rows.length > 0 && <div role="group" aria-label={group.label} key={group.label}>
          <div className="model-section" aria-hidden="true">{group.label}</div>
          {group.rows.map((model, offset) => {
            const position = group.start + offset;
            const id = `${resultsId}-${position}`;
            return <button key={model.id} id={id} type="button" role="option" aria-label={model.id} aria-selected={model.id === value}
              aria-describedby={`${id}-details`} tabIndex={-1} className={`model-option ${index === position ? "active" : ""}`}
              onMouseDown={(event) => event.preventDefault()} onClick={() => choose(model.id)}>
              <span className="model-name">{model.id}{model.promotion && <small>{model.promotion}</small>}
                {model.id === value && <Check aria-hidden size={14} className="ml-auto shrink-0 text-accent" />}</span>
              <span id={`${id}-details`} className="model-metrics">
                <span><span className="sr-only">Context </span>{model.contextWindow ? tokens.format(model.contextWindow) : "—"}</span>
                {columns.map(([key, label]) => <span key={key}><span className="sr-only">{label} </span>{price(model.prices, key)}</span>)}
                <span className="sr-only">USD per million tokens. A dash means the rate is unavailable.</span>
              </span>
            </button>;
          })}
        </div>)}
      </div>
      {!matches.length && <p role="status" className="model-empty">{catalog === null ? "Loading models…" : "No matching models"}</p>}
    </div>}
  </div>;
}
