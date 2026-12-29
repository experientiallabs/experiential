import type { ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import { Menu, useMenu, type MenuEntry } from "./Menu.js";

export interface SelectOption<T extends string> { value: T; label: string; hint?: string; icon?: ReactNode; disabled?: boolean }

/**
 * A choice from a short list, replacing the native `<select>` (no OS-blue popup): a trigger that reads
 * the current label and opens the shared Menu with a check on the current row. `variant="field"` is the
 * 32px bordered form control; `variant="chip"` is the quiet 24px chip for headers and the composer.
 */
/** A field's menu is as wide as the field, and never narrower than this. */
const MIN_MENU_WIDTH = 220;
/** A field's long list scrolls past this height, so it stays near its field (inside a dialog) instead of running to the window's edge. */
export const MAX_MENU_HEIGHT = 320;

export function Select<T extends string>({ value, options, onChange, label, variant = "field", disabled, placeholder, className, id }: {
  value: T | null; options: readonly SelectOption<T>[]; onChange(value: T): void; label: string;
  variant?: "field" | "chip"; disabled?: boolean; placeholder?: string; className?: string; id?: string;
}) {
  const menu = useMenu();
  const current = options.find((option) => option.value === value);
  const entries: MenuEntry[] = options.map((option) => ({
    id: option.value, label: option.label, checked: option.value === value, disabled: option.disabled,
    ...(option.hint ? { hint: option.hint } : {}), run: () => onChange(option.value),
  }));
  return <>
    <button id={id} type="button" className={[variant === "chip" ? "ui-chip ui-select-chip" : "ui-select", className].filter(Boolean).join(" ")}
      aria-haspopup="menu" aria-expanded={menu.anchor !== null} aria-label={`${label}: ${current?.label ?? placeholder ?? ""}`} disabled={disabled}
      onClick={(event) => menu.toggle(event.currentTarget)}
      onKeyDown={(event) => { if (event.key === "ArrowDown" || event.key === "ArrowUp") { event.preventDefault(); menu.open(event.currentTarget); } }}>
      {current?.icon && <span className="ui-chip-icon" aria-hidden="true">{current.icon}</span>}
      <span className="ui-select-value" data-placeholder={current ? undefined : ""}>{current?.label ?? placeholder ?? ""}</span>
      <ChevronDown size={14} aria-hidden="true" className="ui-select-chevron" />
    </button>
    {menu.anchor && <Menu label={label} anchor={menu.anchor} close={menu.close} entries={entries} maxHeight={variant === "field" ? MAX_MENU_HEIGHT : undefined}
      width={"right" in menu.anchor && variant === "field" ? Math.max(MIN_MENU_WIDTH, menu.anchor.right - menu.anchor.left) : undefined} />}
  </>;
}
