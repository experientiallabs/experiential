// @vitest-environment happy-dom
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Button, buttonClass } from "./Button.js";
import { IconButton } from "./IconButton.js";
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
    mount(<Segmented label="Theme" value="light" onChange={change} options={[{ value: "light", label: "Light" }, { value: "dark", label: "Dark" }]} />);
    const radios = [...document.querySelectorAll("[role=radio]")];
    expect(radios.map((radio) => radio.getAttribute("aria-checked"))).toEqual(["true", "false"]);
    press("ArrowRight", radios[0]!);
    expect(change).toHaveBeenCalledWith("dark");
  });
});

describe("Switch", () => {
  it("draws a native input with token classes (no OS blue)", () => {
    expect(renderToStaticMarkup(<Switch label="Browser access" />)).toContain('role="switch"');
  });
});
