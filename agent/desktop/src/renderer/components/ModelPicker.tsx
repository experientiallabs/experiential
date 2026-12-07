import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import { Check, ChevronDown, Layers, Search, Tag } from "lucide-react";
import { NANO_PER_USD, type TokenPrices } from "../../../../src/gateway/token-prices.js";
import type { DesktopModel } from "../../shared.js";

const tokens = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const cents = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2, useGrouping: false });
const exact = new Intl.NumberFormat("en-US", { maximumFractionDigits: 9 });
const rateFields = [["input", "input"], ["output", "output"], ["cacheRead", "cache read"]] as const;

function compactRates(prices: TokenPrices): string {
  const first = rateFields.findIndex(([key]) => prices[key] !== undefined);
  return rateFields.map(([key], index) => {
    const rate = prices[key];
    return rate === undefined ? "–" : (index === first ? "$" : "") + cents.format(rate / NANO_PER_USD);
  }).join("/");
}

function describeRates(prices: TokenPrices): string {
  return rateFields.map(([key, label]) => {
    const rate = prices[key];
    return label + " " + (rate === undefined ? "unavailable" : "$" + exact.format(rate / NANO_PER_USD));
  }).join(", ");
}

function ModelDetails({ model, id }: { model: DesktopModel; id: string }) {
  const prices = model.prices;
  const context = model.contextWindow && model.contextWindow > 0 ? tokens.format(model.contextWindow) + " context" : undefined;
  const hasRates = prices && rateFields.some(([key]) => prices[key] !== undefined);
  const detail = hasRates ? describeRates(prices) + ". USD per million tokens." : undefined;
  return <span id={id} className="model-details">
    {context && <span>{context}</span>}
    {hasRates && <>
      {context && <span aria-hidden="true">·</span>}
      <span className="model-rates" aria-hidden="true" title={detail}>{compactRates(prices)}</span>
      <span className="sr-only">{detail}</span>
    </>}
  </span>;
}

export function ModelPicker({ models, value, onChange, disabled }: {
  models: DesktopModel[]; value: string; onChange: (id: string) => void; disabled: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [promotionalOnly, setPromotionalOnly] = useState(false);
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
    if (promotionalOnly && !model.promotion) return false;
    const text = `${model.id} ${model.promotion ? "promotional " + model.promotion : ""}`.toLowerCase();
    return words.every((word) => text.includes(word));
  });
  const promoted = matches.filter((model) => model.promotion);
  const other = matches.filter((model) => !model.promotion);
  const groups = [{ label: "Promotional", rows: promoted, start: 0 }, { label: "Models", rows: other, start: promoted.length }];
  const index = Math.min(active, matches.length - 1);
  function close() { setOpen(false); trigger.current?.focus(); }
  function choose(id: string) { onChange(id); close(); }
  function keyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing) return;
    if (event.key === "Enter") {
      event.preventDefault();
      if (!matches.length) return;
      const picked = index < promoted.length ? promoted[index] : other[index - promoted.length];
      if (picked) choose(picked.id);
    } else if (matches.length && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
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
        setCatalog(null); setQuery(""); setPromotionalOnly(false); setActive(0); setOpen(true);
      }}>
      <Layers size={14} /><span>{value || "No models available"}</span><ChevronDown size={12} />
    </button>
    {visible && <div role="dialog" aria-label="Choose a model" className="model-popover">
      <div className="model-toolbar">
        <div className="model-search"><Search size={15} /><input ref={search} role="combobox" aria-label="Search models"
          aria-autocomplete="list" aria-expanded="true" aria-controls={resultsId} aria-activedescendant={index >= 0 ? `${resultsId}-${index}` : undefined}
          placeholder="Search models…" value={query} onChange={(event) => { setQuery(event.target.value); setActive(0); list.current?.scrollTo(0, 0); }} onKeyDown={keyDown} /></div>
        <button className="model-promo-filter" type="button" aria-pressed={promotionalOnly} aria-controls={resultsId}
          onClick={() => { setPromotionalOnly(!promotionalOnly); setActive(0); list.current?.scrollTo(0, 0); search.current?.focus(); }}>
          <Tag size={12} aria-hidden="true" />Promotional
        </button>
      </div>
      <div ref={list} id={resultsId} role="listbox" aria-label="Available models" aria-busy={catalog === null} className="model-results">
        {groups.map((group) => group.rows.length > 0 && <div role="group" aria-label={group.label} key={group.label}>
          {!promotionalOnly && <div className="model-section" aria-hidden="true">{group.label}</div>}
          {group.rows.map((model, offset) => {
            const position = group.start + offset;
            const id = `${resultsId}-${position}`;
            return <button key={model.id} id={id} type="button" role="option" aria-label={model.id} aria-selected={model.id === value}
              aria-describedby={`${id}-details`} tabIndex={-1} className={`model-option ${index === position ? "active" : ""}`}
              onMouseDown={(event) => event.preventDefault()} onClick={() => choose(model.id)}>
              <span className="model-name">{model.id}{model.promotion && <small>{model.promotion}</small>}
                {model.id === value && <Check aria-hidden size={14} className="ml-auto shrink-0 text-accent" />}</span>
              <ModelDetails model={model} id={`${id}-details`} />
            </button>;
          })}
        </div>)}
      </div>
      {!matches.length && <p role="status" className="model-empty">{catalog === null ? "Loading models…" :
        promotionalOnly ? "No matching promotional models" : "No matching models"}</p>}
    </div>}
  </div>;
}
