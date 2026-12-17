import { createContext, useContext, useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import { Check, ChevronDown, Layers, Search, Tag } from "lucide-react";
import { NANO_PER_USD, type TokenPrices } from "../../../../src/gateway/token-prices.js";
import type { DesktopModel, PromotionStatus } from "../../shared.js";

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
  const detail = hasRates ? describeRates(prices) + ". USD per million tokens." +
    (model.priceIsUpperBound ? " Maximum rates. Your plan may cost less." : "") : undefined;
  return <span id={id} className="model-details">
    {context && <span>{context}</span>}
    {hasRates && <>
      {context && <span aria-hidden="true">·</span>}
      <span className="model-rates" aria-hidden="true" title={detail}>{model.priceIsUpperBound && "≤"}{compactRates(prices)}</span>
      <span className="sr-only">{detail}</span>
    </>}
  </span>;
}

const DEFAULT_ROLES: Record<string, string> = { "experiential-small": "Small default", "experiential-medium": "Medium default", "experiential-large": "Large default" };

/** The name a person recognizes: an alias shows the model it serves now, never only its internal name. */
export function modelLabel(model: DesktopModel): string {
  if (model.resolvesTo) return model.resolvesTo.name ?? model.resolvesTo.id;
  return model.name ?? model.id;
}

/** A short note that the row is an alias, e.g. "Large default" for experiential-large. */
function aliasNote(model: DesktopModel): string | undefined {
  if (!model.resolvesTo && !DEFAULT_ROLES[model.id]) return undefined;
  return DEFAULT_ROLES[model.id] ?? model.id;
}

/** Resolves a model id to its display label wherever the picker's catalog is not at hand. */
export const ModelNames = createContext<(id: string) => string>((id) => id);
export function useModelName(): (id: string) => string { return useContext(ModelNames); }
export function modelNamer(models: readonly DesktopModel[]): (id: string) => string {
  return (id) => { const known = models.find((entry) => entry.id === id); return known ? modelLabel(known) : id; };
}

const emptyPromotions: Record<PromotionStatus, string> = {
  loading: "Loading promotions…", partial: "Some promotion details are unavailable.", ready: "No matching promotional models"
};

export function ModelPicker({ models, promotionStatus, value, onChange, disabled }: {
  models: DesktopModel[]; promotionStatus: PromotionStatus; value: string; onChange: (id: string) => void; disabled: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [promotionalOnly, setPromotionalOnly] = useState(false);
  const [highlightedId, setHighlightedId] = useState<string | null>(null);
  const container = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const resultsId = useId();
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

  const rows = visible ? models : [];
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const matches = rows.filter((model) => {
    if (promotionalOnly && !model.promotion) return false;
    const text = `${model.id} ${modelLabel(model)} ${model.resolvesTo?.id ?? ""} ${model.promotion ? "promotional " + model.promotion : ""}`.toLowerCase();
    return words.every((word) => text.includes(word));
  });
  const promoted = matches.filter((model) => model.promotion);
  const other = matches.filter((model) => !model.promotion);
  const groups = [{ label: "Promotional", rows: promoted, start: 0 }, { label: "Models", rows: other, start: promoted.length }];
  const ordered = [...promoted, ...other];
  const selected = models.find((model) => model.id === value);
  const index = ordered.length ? Math.max(0, ordered.findIndex((row) => row.id === highlightedId)) : -1;
  function close() { setOpen(false); trigger.current?.focus(); }
  function choose(id: string) { onChange(id); close(); }
  function keyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing) return;
    if (event.key === "Enter") {
      event.preventDefault();
      const picked = ordered[index];
      if (picked) choose(picked.id);
    } else if (matches.length && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
      event.preventDefault();
      const next = (index + (event.key === "ArrowDown" ? 1 : -1) + matches.length) % matches.length;
      setHighlightedId(ordered[next]!.id);
      document.getElementById(`${resultsId}-${next}`)?.scrollIntoView({ block: "nearest" });
    }
  }
  return <div ref={container} className="model-picker" onBlur={(event) => {
    if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
  }} onKeyDown={(event) => { if (event.key === "Escape" && visible) { event.preventDefault(); close(); } }}>
    <button ref={trigger} className="model-trigger" type="button" aria-label={`Choose model, ${selected ? modelLabel(selected) : value || "no models available"}`}
      aria-haspopup="dialog" aria-expanded={visible} disabled={disabled || !models.length} onClick={() => {
        if (visible) { close(); return; }
        setQuery(""); setPromotionalOnly(false);
        setHighlightedId((models.find((entry) => entry.promotion) ?? models[0])?.id ?? null);
        setOpen(true);
      }}>
      <Layers size={14} /><span title={selected?.resolvesTo ? `${modelLabel(selected)} (${selected.id})` : value}>{selected ? modelLabel(selected) : value || "No models available"}</span><ChevronDown size={12} />
    </button>
    {visible && <div role="dialog" aria-label="Choose a model" className="model-popover">
      <div className="model-toolbar">
        <div className="model-search"><Search size={15} /><input ref={search} role="combobox" aria-label="Search models"
          aria-autocomplete="list" aria-expanded="true" aria-controls={resultsId} aria-activedescendant={index >= 0 ? `${resultsId}-${index}` : undefined}
          placeholder="Search models…" value={query} onChange={(event) => { setQuery(event.target.value); setHighlightedId(null); list.current?.scrollTo(0, 0); }} onKeyDown={keyDown} /></div>
        <button className="model-promo-filter" type="button" aria-pressed={promotionalOnly} aria-controls={resultsId}
          onClick={() => { setPromotionalOnly(!promotionalOnly); setHighlightedId(null); list.current?.scrollTo(0, 0); search.current?.focus(); }}>
          <Tag size={12} aria-hidden="true" />Promotional
        </button>
      </div>
      <div ref={list} id={resultsId} role="listbox" aria-label="Available models" className="model-results">
        {groups.map((group) => group.rows.length > 0 && <div role="group" aria-label={group.label} key={group.label}>
          {!promotionalOnly && <div className="model-section" aria-hidden="true">{group.label}</div>}
          {group.rows.map((model, offset) => {
            const position = group.start + offset;
            const id = `${resultsId}-${position}`;
            const note = aliasNote(model);
            return <button key={model.id} id={id} type="button" role="option" aria-label={note ? `${modelLabel(model)}, ${model.id}` : model.id} aria-selected={model.id === value}
              aria-describedby={`${id}-details`} tabIndex={-1} className={`model-option ${index === position ? "active" : ""}`}
              onMouseDown={(event) => event.preventDefault()} onClick={() => choose(model.id)}>
              <span className="model-name">{modelLabel(model)}{note && <span className="model-alias" title={model.id}>{note}</span>}{model.promotion && <small>{model.promotion}</small>}
                {model.id === value && <Check aria-hidden size={14} className="ml-auto shrink-0 text-accent" />}</span>
              <ModelDetails model={model} id={`${id}-details`} />
            </button>;
          })}
        </div>)}
      </div>
      {matches.length > 0 && promotionalOnly && promotionStatus === "partial" &&
        <p role="status" className="model-empty">{emptyPromotions.partial}</p>}
      {!matches.length && <p role="status" className="model-empty">{promotionalOnly ? emptyPromotions[promotionStatus] : "No matching models"}</p>}
    </div>}
  </div>;
}
