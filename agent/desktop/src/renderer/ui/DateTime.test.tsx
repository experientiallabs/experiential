// @vitest-environment happy-dom
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { addDays, addMonths, firstDayOfWeek, monthGrid, parseTime, startOfWeek, validDay } from "./calendar.js";
import { DateTimeField, formatValue } from "./DateTime.js";
import { click, mount, press } from "./test-helpers.js";

beforeEach(() => { document.documentElement.lang = "en-US"; vi.stubGlobal("requestAnimationFrame", (run: () => void) => { run(); return 0; }); });
afterEach(() => { document.body.innerHTML = ""; vi.unstubAllGlobals(); });

describe("calendar arithmetic", () => {
  it("steps days and months without skipping, clamping to the month's last day", () => {
    expect(addDays("2026-03-28", 4)).toBe("2026-04-01");
    expect(addMonths("2026-01-31", 1)).toBe("2026-02-28");
    expect(addMonths("2026-12-15", 1)).toBe("2027-01-15");
    expect(validDay("2026-02-30")).toBeNull();
    expect(startOfWeek("2026-12-19", 1)).toBe("2026-12-14");
  });
  it("draws six weeks from the week's first day", () => {
    const days = monthGrid("2026-12-19", 1);
    expect(days).toHaveLength(42);
    expect(days[0]).toBe("2026-11-30");
    expect(monthGrid("2026-12-19", 0)[0]).toBe("2026-11-29");
    expect(firstDayOfWeek("en-US")).toBe(0);
    expect(firstDayOfWeek("de-DE")).toBe(1);
  });
  it("reads the common spellings of a time and refuses the rest", () => {
    expect(["9", "930", "9:30", "09.30", "21h30", "9:30 pm", "9pm", "12am"].map(parseTime)).toEqual(["09:00", "09:30", "09:30", "09:30", "21:30", "21:30", "21:00", "00:00"]);
    expect(["25:00", "9:75", "13pm", "noon", ""].map(parseTime)).toEqual([null, null, null, null, null]);
  });
  it("formats in the document's language", () => {
    expect(formatValue("date", "2026-03-04", "en-US")).toBe("Mar 4, 2026");
    expect(formatValue("date", "2026-03-04", "de-DE")).toBe("04.03.2026");
    expect(formatValue("time", "21:30", "en-GB")).toBe("21:30");
    expect(formatValue("date", "", "en-US")).toBe("");
  });
});

function Harness({ mode, initial, change, min }: { mode: "date" | "time" | "datetime"; initial: string; change(value: string): void; min?: string }) {
  const [value, setValue] = useState(initial);
  return <DateTimeField mode={mode} label="Due" value={value} min={min} clearable onChange={(next) => { setValue(next); change(next); }} />;
}

describe("DateTimeField", () => {
  it("opens a month grid on the chosen day and moves with the keyboard", () => {
    const change = vi.fn();
    mount(<Harness mode="date" initial="2026-12-19" change={change} />);
    const trigger = document.querySelector<HTMLButtonElement>(".ui-datetime")!;
    expect(trigger.getAttribute("aria-label")).toBe("Due: Dec 19, 2026");
    click(trigger);
    expect(document.querySelectorAll(".ui-cal-day")).toHaveLength(42);
    expect(document.activeElement?.getAttribute("data-date")).toBe("2026-12-19");
    expect(document.querySelector("[data-selected]")?.getAttribute("data-date")).toBe("2026-12-19");
    press("ArrowRight"); expect(document.activeElement?.getAttribute("data-date")).toBe("2026-12-20");
    press("ArrowDown"); expect(document.activeElement?.getAttribute("data-date")).toBe("2026-12-27");
    press("PageDown"); expect(document.activeElement?.getAttribute("data-date")).toBe("2027-01-27");
    expect(document.querySelector(".ui-cal-title")?.textContent).toBe("January 2027");
    press("Home"); expect(document.activeElement?.getAttribute("data-date")).toBe("2027-01-24");
    click(document.activeElement);
    expect(change).toHaveBeenLastCalledWith("2027-01-24");
    expect(document.querySelector(".ui-popover")).toBeNull();
    expect(document.activeElement).toBe(trigger);
    click(trigger); click(trigger);
    expect(document.querySelector(".ui-popover")).toBeNull();
  });
  it("keeps days before min unchoosable and clears an optional value", () => {
    const change = vi.fn();
    mount(<Harness mode="date" initial="2026-12-19" min="2026-12-10" change={change} />);
    click(document.querySelector(".ui-datetime"));
    expect(document.querySelector<HTMLButtonElement>('[data-date="2026-12-09"]')!.disabled).toBe(true);
    (document.querySelector('[data-date="2026-12-19"]') as HTMLElement).focus();
    press("ArrowUp"); press("ArrowUp"); press("PageUp");
    expect(document.activeElement?.getAttribute("data-date")).toBe("2026-12-10");
    click([...document.querySelectorAll<HTMLButtonElement>(".ui-datetime-action")].find((button) => button.textContent === "Clear"));
    expect(change).toHaveBeenLastCalledWith("");
    expect(document.querySelector(".ui-datetime .ui-select-value")?.textContent).toBe("Choose a date");
  });
  it("takes a typed time, flags a wrong one, and picks from the list", () => {
    const change = vi.fn();
    mount(<Harness mode="time" initial="09:00" change={change} />);
    click(document.querySelector(".ui-datetime"));
    const input = document.querySelector<HTMLInputElement>(".ui-time-input")!;
    expect(document.activeElement).toBe(input);
    const type = (text: string) => { const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!; setter.call(input, text); input.dispatchEvent(new Event("input", { bubbles: true })); };
    type("25:99"); press("Enter", input);
    expect(input.getAttribute("aria-invalid")).toBe("true");
    expect(document.querySelector("[role=alert]")?.textContent).toBe("Enter a time like 09:30");
    expect(change).not.toHaveBeenCalled();
    type("7:45 pm"); press("Enter", input);
    expect(change).toHaveBeenLastCalledWith("19:45");
    click(document.querySelector(".ui-datetime"));
    click(document.querySelector('[data-time="10:30"]'));
    expect(change).toHaveBeenLastCalledWith("10:30");
  });
  it("combines a day and a time, keeping open after the day and closing after the time", () => {
    const change = vi.fn();
    mount(<Harness mode="datetime" initial="2026-12-19T08:00" change={change} />);
    click(document.querySelector(".ui-datetime"));
    click(document.querySelector('[data-date="2026-12-21"]'));
    expect(change).toHaveBeenLastCalledWith("2026-12-21T08:00");
    expect(document.querySelector(".ui-popover")).not.toBeNull();
    click(document.querySelector('[data-time="14:00"]'));
    expect(change).toHaveBeenLastCalledWith("2026-12-21T14:00");
    expect(document.querySelector(".ui-popover")).toBeNull();
  });
});
