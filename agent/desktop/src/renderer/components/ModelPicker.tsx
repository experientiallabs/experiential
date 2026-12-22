import { createContext, useContext, useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Check, ChevronDown, Search, Tag } from "lucide-react";
import { NANO_PER_USD, type TokenPrices } from "../../../../src/gateway/token-prices.js";
import type { DesktopModel, PromotionStatus } from "../../shared.js";
import { Popover } from "../ui/Popover.js";
import { creditsFromUsd, formatCredits } from "../ui/Credits.js";
import { rectOf } from "../ui/position.js";
import { uiWords, type ModelPickerWords } from "../ui/text.js";
import { modelLabel, pickerGroups, type PickerRow } from "./model-groups.js";

export { modelLabel };

const tokens = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });

/** "200 / 800 credits per 1M tokens": input and output, in credits, the one price format. */
function ratesText(prices: TokenPrices | undefined, upTo: boolean, words: ModelPickerWords): string | undefined {
  if (prices?.input === undefined || prices.output === undefined) return undefined;
  const credits = (nano: number) => formatCredits(creditsFromUsd(nano / NANO_PER_USD));
  return words.rates(credits(prices.input), credits(prices.output), upTo);
}

function ModelDetails({ model, id, words }: { model: DesktopModel; id: string; words: ModelPickerWords }) {
  const context = model.contextWindow && model.contextWindow > 0 ? words.context(tokens.format(model.contextWindow)) : undefined;
  const rates = ratesText(model.prices, !!model.priceIsUpperBound, words);
  return <span id={id} className="model-details">
    {context && <span>{context}</span>}
    {context && rates && <span aria-hidden="true">·</span>}
    {rates && <span className="model-rates" title={words.ratesTitle}>{rates}</span>}
  </span>;
}

/** Resolves a model id to its display label wherever the picker's catalog is not at hand. */
export const ModelNames = createContext<(id: string) => string>((id) => id);
export function useModelName(): (id: string) => string { return useContext(ModelNames); }
export function modelNamer(models: readonly DesktopModel[]): (id: string) => string {
  return (id) => { const known = models.find((entry) => entry.id === id); return known ? modelLabel(known) : id; };
}

/** The muted note on a row: the default role an alias gives it ("Large default"), never the alias id. */
function roleNote(row: PickerRow, words: ModelPickerWords): string | undefined {
  return row.roles.length ? row.roles.map((role) => words.role[role]).join(", ") : undefined;
}

/**
 * The model picker: one row per real model (aliases fold into the model they serve as a muted role
 * note), its context and its price in credits per million tokens, the model in use pinned on top as
 * Current. `variant="chip"` is the quiet composer trigger, `"field"` the bordered form control.
 */
export function ModelPicker({ models, promotionStatus, value, onChange, disabled, variant = "field", side = "below" }: {
  models: DesktopModel[]; promotionStatus: PromotionStatus; value: string; onChange: (id: string) => void; disabled: boolean;
  variant?: "field" | "chip"; side?: "above" | "below";
}) {
  const words = uiWords().models;
  const [anchor, setAnchor] = useState<ReturnType<typeof rectOf> | null>(null);
  const [query, setQuery] = useState("");
  const [promotionalOnly, setPromotionalOnly] = useState(false);
  const [highlightedId, setHighlightedId] = useState<string | null>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const resultsId = useId();
  const closedByPress = useRef(false);
  const visible = !!anchor && !disabled && models.length > 0;
  useEffect(() => { if (anchor && !visible) setAnchor(null); }, [anchor, visible]);
  // The popover is hidden until it is placed, and a hidden field cannot take focus: retry for a few frames.
  useEffect(() => {
    if (!visible) return;
    let frame = 0, tries = 0;
    const focus = () => { search.current?.focus(); if (document.activeElement !== search.current && ++tries < 10) frame = requestAnimationFrame(focus); };
    focus();
    return () => cancelAnimationFrame(frame);
  }, [visible]);

  const { groups, ordered } = pickerGroups(visible ? models : [], value, query, promotionalOnly);
  const keys = ordered.map((row) => row.id);
  const index = keys.length ? Math.max(0, keys.indexOf(highlightedId ?? "\u0000")) : -1;
  const selected = models.find((model) => model.id === value);
  const shown = selected ? modelLabel(selected) : value;
  function close() { setAnchor(null); trigger.current?.focus(); }
  function dismiss() {
    setAnchor(null);
    // The popover closes on a press outside it; when that press is on the trigger, its click must not reopen it.
    const press = typeof window !== "undefined" ? window.event : undefined;
    closedByPress.current = press?.type === "pointerdown" && !!trigger.current?.contains(press.target as Node);
  }
  function choose(id: string) { onChange(id); close(); }
  function keyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing) return;
    if (event.key === "Enter") {
      event.preventDefault();
      const picked = keys[index];
      if (picked !== undefined) choose(picked);
    } else if (keys.length && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
      event.preventDefault();
      const next = (index + (event.key === "ArrowDown" ? 1 : -1) + keys.length) % keys.length;
      setHighlightedId(keys[next]!);
      document.getElementById(`${resultsId}-${next}`)?.scrollIntoView({ block: "nearest" });
    } else if (event.key === "Escape") {
      event.preventDefault(); close();
    }
  }
  function reset() { setHighlightedId(null); list.current?.scrollTo(0, 0); }
  const option = (key: string, position: number, name: string, note: string | undefined, body: ReactNode, extra?: ReactNode) =>
    <button key={key} id={`${resultsId}-${position}`} type="button" role="option" aria-label={note ? `${name}, ${note}` : name}
      aria-selected={key === value} aria-describedby={body ? `${resultsId}-${position}-details` : undefined} tabIndex={-1}
      className={`model-option ${index === position ? "active" : ""}`} onMouseDown={(event) => event.preventDefault()} onClick={() => choose(key)}>
      <span className="model-name"><span className="truncate">{name}</span>{note && <span className="model-alias">{note}</span>}{extra}
        {key === value && <Check aria-hidden size={14} className="model-check" />}</span>
      {body}
    </button>;
  return <div className="model-picker">
    <button ref={trigger} className={variant === "chip" ? "ui-chip ui-select-chip model-trigger" : "ui-select model-trigger"} type="button"
      aria-label={words.choose(shown || words.none)}
      aria-haspopup="dialog" aria-expanded={visible} disabled={disabled || !models.length} onClick={() => {
        if (closedByPress.current || visible) { closedByPress.current = false; close(); return; }
        setQuery(""); setPromotionalOnly(false);
        // The highlight starts on the model in use, the first row.
        setHighlightedId(null);
        setAnchor(rectOf(trigger.current!));
      }}>
      <span className="ui-select-value">{shown || words.none}</span><ChevronDown size={14} aria-hidden="true" className="ui-select-chevron" />
    </button>
    {visible && <Popover anchor={anchor} close={dismiss} side={side} label={words.dialog} width={340} className="model-popover">
      <div className="model-toolbar">
        <div className="model-search"><Search size={14} aria-hidden="true" /><input ref={search} role="combobox" aria-label={words.search}
          aria-autocomplete="list" aria-expanded="true" aria-controls={resultsId} aria-activedescendant={index >= 0 ? `${resultsId}-${index}` : undefined}
          placeholder={words.search} value={query} onChange={(event) => { setQuery(event.target.value); reset(); }} onKeyDown={keyDown} /></div>
        <button className={`ui-chip model-promo-filter`} type="button" aria-pressed={promotionalOnly} data-selected={promotionalOnly || undefined} aria-controls={resultsId}
          onClick={() => { setPromotionalOnly(!promotionalOnly); reset(); search.current?.focus(); }}>
          <span className="ui-chip-icon" aria-hidden="true"><Tag size={12} /></span>{words.promotional}
        </button>
      </div>
      <div ref={list} id={resultsId} role="listbox" aria-label={words.list} className="model-results">
        {groups.map((group) => group.rows.length > 0 && <div role="group" aria-label={words[group.label]} key={group.label}>
          {!promotionalOnly && <div className="model-section" aria-hidden="true">{words[group.label]}</div>}
          {group.rows.map((row, at) => {
            const position = group.start + at;
            return option(row.id, position, modelLabel(row), roleNote(row, words), <ModelDetails model={row} id={`${resultsId}-${position}-details`} words={words} />,
              row.promotion && <span className="model-promo">{row.promotion}</span>);
          })}
        </div>)}
      </div>
      {ordered.length > 0 && promotionalOnly && promotionStatus === "partial" && <p role="status" className="model-empty">{words.partialPromotions}</p>}
      {!ordered.length && <p role="status" className="model-empty">{promotionalOnly ? { loading: words.loadingPromotions, partial: words.partialPromotions, ready: words.noPromotions }[promotionStatus] : words.noMatches}</p>}
    </Popover>}
  </div>;
}
