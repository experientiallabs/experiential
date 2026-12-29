// @vitest-environment happy-dom
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ModelNames } from "../components/ModelPicker.js";
import { ApprovalCard } from "./ApprovalCard.js";
import { Card, CardActions } from "./Card.js";
import { Credits, creditsLabel, formatCredits } from "./Credits.js";
import { Kbd, shortcutKeys } from "./Kbd.js";
import { ModelName } from "./ModelName.js";
import { SettingsRow, SettingsSection } from "./Settings.js";
import { click, mount, press } from "./test-helpers.js";

afterEach(() => { document.body.innerHTML = ""; });

describe("Card", () => {
  it("is one grey card class, a section by default, with padding only when asked", () => {
    expect(renderToStaticMarkup(<Card aria-label="Files">x</Card>)).toBe('<section class="ui-card" aria-label="Files">x</section>');
    expect(renderToStaticMarkup(<Card as="figure" padding="flush" className="media-card">x</Card>)).toBe('<figure class="ui-card media-card" data-padding="flush">x</figure>');
    expect(renderToStaticMarkup(<Card as="details" padding="compact" />)).toBe('<details class="ui-card" data-padding="compact"></details>');
  });
  it("holds its actions in one row", () => {
    expect(renderToStaticMarkup(<CardActions><button type="button">Open</button></CardActions>)).toBe('<div class="ui-card-actions"><button type="button">Open</button></div>');
  });
});

describe("ModelName", () => {
  const namer = (id: string) => (id === "experiential-large" ? "GPT Astra" : id);
  it("shows the resolved name, with the alias only as a tooltip unless asked", () => {
    const plain = renderToStaticMarkup(<ModelNames.Provider value={namer}><ModelName id="experiential-large" /></ModelNames.Provider>);
    expect(plain).toContain(">GPT Astra<");
    expect(plain).toContain('title="experiential-large"');
    expect(plain).not.toContain("<small");
    const noted = renderToStaticMarkup(<ModelNames.Provider value={namer}><ModelName id="experiential-large" showAlias /></ModelNames.Provider>);
    expect(noted).toContain('<small class="ui-model-alias">experiential-large</small>');
  });
  it("shows a plain model once, with no note", () => {
    expect(renderToStaticMarkup(<ModelNames.Provider value={namer}><ModelName id="m-1" showAlias /></ModelNames.Provider>)).not.toContain("<small");
  });
});

describe("Credits", () => {
  it("formats credits, never dollars", () => {
    expect(formatCredits(2000, "en")).toBe("2,000");
    expect(formatCredits(12.345, "en")).toBe("12.3");
    expect(formatCredits(1.234, "en")).toBe("1.23");
    expect(formatCredits(0.004, "en")).toBe("<0.01");
    expect(creditsLabel(1, "en")).toBe("1 credit");
    expect(renderToStaticMarkup(<Credits usd={0.2} />)).toContain("20 credits");
    expect(renderToStaticMarkup(<Credits usd={0.2} />)).not.toContain("$");
  });
});

describe("ApprovalCard", () => {
  const card = (decide: (value: string) => void, extra = {}) => <ApprovalCard title="Run a command" summary="exp-code wants to run a command."
    target="npm test" onDecide={decide} {...extra} />;
  it("shows our mark, a human title, one line and the target, without tool ids", () => {
    const html = renderToStaticMarkup(card(() => {}));
    expect(html).toContain("ui-approval-mark");
    expect(html).toContain("Run a command");
    expect(html).toContain('class="ui-approval-target" title="npm test"');
    expect(html).not.toContain("<hr");
  });
  it("declines on Escape and offers always-allow behind the split", () => {
    const decide = vi.fn();
    mount(card(decide, { alwaysLabel: "Always allow in this chat", details: <pre>{"{}"}</pre> }));
    press("Escape", document.querySelector(".ui-approval button")!);
    expect(decide).toHaveBeenLastCalledWith("deny");
    click(document.querySelector("[aria-label='More ways to allow']"));
    click(document.querySelector(".ui-menu [role=menuitem]"));
    expect(decide).toHaveBeenLastCalledWith("allow-always");
    click([...document.querySelectorAll("button")].find((button) => button.textContent === "Allow for this chat"));
    expect(decide).toHaveBeenLastCalledWith("allow-chat");
  });
});

describe("small pieces", () => {
  it("settings rows label their control by the title", () => {
    const html = renderToStaticMarkup(<SettingsSection title="Appearance"><SettingsRow title="Theme" controlId="read"><input id="read" /></SettingsRow></SettingsSection>);
    expect(html).toContain('<label class="settings-row-title"');
    expect(html).toContain('for="read"');
    expect(html).toContain('class="settings-card"');
  });
  it("splits shortcuts into keys", () => {
    expect(shortcutKeys("⌘⇧K")).toEqual(["⌘", "⇧", "K"]);
    expect(shortcutKeys("Ctrl+Shift+K")).toEqual(["Ctrl", "Shift", "K"]);
  });
  it("draws a whole shortcut in one keycap", () => {
    const html = renderToStaticMarkup(<Kbd keys={["⌘", ","]} />);
    expect(html.match(/<kbd/g)).toHaveLength(1);
    expect(html).toContain("<span>⌘</span><span>,</span>");
  });
});
