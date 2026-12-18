// @vitest-environment happy-dom
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Button, buttonClass } from "./Button.js";
import { Checkbox } from "./Checkbox.js";
import { Chip } from "./Chip.js";
import { IconButton } from "./IconButton.js";
import { RadioGroup } from "./Radio.js";
import { Segmented } from "./Segmented.js";
import { Select } from "./Select.js";
import { Switch } from "./Switch.js";
import { click, mount, press } from "./test-helpers.js";

afterEach(() => { document.body.innerHTML = ""; });

describe("Button", () => {
  it("maps variant and size onto the shared classes", () => {
    expect(buttonClass()).toBe("button");
    expect(buttonClass("primary", "sm")).toBe("button primary sm");
    expect(renderToStaticMarkup(<Button variant="danger">Delete</Button>)).toBe('<button type="button" class="button danger">Delete</button>');
  });
  it("names icon buttons and never draws them round", () => {
    const html = renderToStaticMarkup(<IconButton label="Close" icon={<svg />} />);
    expect(html).toContain('aria-label="Close"');
    expect(html).toContain('class="ui-icon-button"');
    expect(html).toContain('data-size="28"');
  });
});

describe("Chip", () => {
  it("is a span when it only labels and a button when it acts", () => {
    expect(renderToStaticMarkup(<Chip>Design</Chip>)).toMatch(/^<span class="ui-chip">/);
    expect(renderToStaticMarkup(<Chip onClick={() => {}}>Design</Chip>)).toMatch(/^<button type="button" class="ui-chip"/);
  });
});

describe("Select", () => {
  it("reads the current label and picks through the shared menu with a check", () => {
    const change = vi.fn();
    mount(<Select label="Turn time" value="5" onChange={change} options={[{ value: "1", label: "1 minute" }, { value: "5", label: "5 minutes" }]} />);
    const trigger = document.querySelector<HTMLButtonElement>(".ui-select")!;
    expect(trigger.textContent).toBe("5 minutes");
    click(trigger);
    const rows = [...document.querySelectorAll(".ui-menu [role=menuitemcheckbox]")];
    expect(rows.map((row) => row.getAttribute("aria-checked"))).toEqual(["false", "true"]);
    click(rows[0]);
    expect(change).toHaveBeenCalledWith("1");
    expect(document.querySelector(".ui-menu")).toBeNull();
  });
});

describe("Segmented", () => {
  it("is a radio group whose arrows move the choice", () => {
    const change = vi.fn();
    mount(<Segmented label="Isolation" value="bot" onChange={change} options={[{ value: "bot", label: "Per bot" }, { value: "shared", label: "Shared" }]} />);
    const radios = [...document.querySelectorAll("[role=radio]")];
    expect(radios.map((radio) => radio.getAttribute("aria-checked"))).toEqual(["true", "false"]);
    press("ArrowRight", radios[0]!);
    expect(change).toHaveBeenCalledWith("shared");
  });
});

describe("Checkbox, RadioGroup, Switch", () => {
  it("draw native inputs with token classes (no OS blue)", () => {
    expect(renderToStaticMarkup(<Checkbox label="Nova" defaultChecked />)).toContain('type="checkbox" class="ui-check-box"');
    expect(renderToStaticMarkup(<Switch label="Voice" />)).toContain('role="switch"');
    const html = renderToStaticMarkup(<RadioGroup label="Mode" value="a" onChange={() => {}} options={[{ value: "a", label: "A", description: "First" }, { value: "b", label: "B" }]} />);
    expect(html.match(/class="ui-radio"/g)).toHaveLength(2);
    expect(html).toContain("First");
  });
  it("sets indeterminate on the input", () => {
    mount(<Checkbox label="All" indeterminate />);
    expect(document.querySelector<HTMLInputElement>("input")!.indeterminate).toBe(true);
  });
});
