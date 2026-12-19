// @vitest-environment happy-dom
import { act } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ModelNames } from "../components/ModelPicker.js";
import { ApprovalCard } from "./ApprovalCard.js";
import { Card, CardActions } from "./Card.js";
import { Avatar, initialOf } from "./Avatar.js";
import { Credits, creditsLabel, formatCredits } from "./Credits.js";
import { EmptyState } from "./EmptyState.js";
import { Kbd, shortcutKeys } from "./Kbd.js";
import { MediaViewer, stepIndex } from "./MediaViewer.js";
import { ModelName } from "./ModelName.js";
import { SettingsRow, SettingsSection } from "./Settings.js";
import { Badge, StatusDot } from "./StatusDot.js";
import { click, mount, press } from "./test-helpers.js";

afterEach(() => { document.body.innerHTML = ""; });

describe("Card", () => {
  it("is one grey card class, a section by default, with padding only when asked", () => {
    expect(renderToStaticMarkup(<Card aria-label="Files">x</Card>)).toBe('<section class="ui-card" aria-label="Files">x</section>');
    expect(renderToStaticMarkup(<Card as="figure" padding="flush" className="crew-widget">x</Card>)).toBe('<figure class="ui-card crew-widget" data-padding="flush">x</figure>');
    expect(renderToStaticMarkup(<Card as="details" padding="compact" />)).toBe('<details class="ui-card" data-padding="compact"></details>');
  });
  it("holds its actions in one row", () => {
    expect(renderToStaticMarkup(<CardActions><button type="button">Open</button></CardActions>)).toBe('<div class="ui-card-actions"><button type="button">Open</button></div>');
  });
});

describe("Avatar", () => {
  it("is a circle with the initial and no shape option", () => {
    const html = renderToStaticMarkup(<Avatar name="nova" color="teal" size={36} />);
    expect(html).toBe('<span aria-hidden="true" class="ui-avatar" data-color="teal" data-size="36">N</span>');
    expect(initialOf("  ")).toBe("?");
  });
  it("keeps the initial until a picture loads and after one fails", () => {
    expect(renderToStaticMarkup(<Avatar name="Orin" src="orin.png" />)).toContain(">O<img");
    mount(<Avatar name="Orin" src="orin.png" />);
    const avatar = document.querySelector(".ui-avatar")!;
    act(() => { avatar.querySelector("img")!.dispatchEvent(new Event("error")); });
    expect(avatar.querySelector("img")).toBeNull();
    expect(avatar.textContent).toBe("O");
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
  const card = (decide: (value: string) => void, extra = {}) => <ApprovalCard title="Click Send in Mail" summary="Nova wants to click a button in Mail."
    target="Send button" onDecide={decide} {...extra} />;
  it("shows our mark, a human title, one line and the target, without tool ids", () => {
    const html = renderToStaticMarkup(card(() => {}));
    expect(html).toContain("ui-approval-mark");
    expect(html).toContain("Click Send in Mail");
    expect(html).toContain('class="ui-approval-target" title="Send button"');
    expect(html).not.toContain("<hr");
  });
  it("declines on Escape and offers always-allow behind the split", () => {
    const decide = vi.fn();
    mount(card(decide, { alwaysLabel: "Always allow for Nova", details: <pre>{"{}"}</pre> }));
    press("Escape", document.querySelector(".ui-approval button")!);
    expect(decide).toHaveBeenLastCalledWith("deny");
    click(document.querySelector("[aria-label='More ways to allow']"));
    click(document.querySelector(".ui-menu [role=menuitem]"));
    expect(decide).toHaveBeenLastCalledWith("allow-always");
    click([...document.querySelectorAll("button")].find((button) => button.textContent === "Allow for this chat"));
    expect(decide).toHaveBeenLastCalledWith("allow-chat");
  });
});

describe("MediaViewer", () => {
  it("wraps steps and moves with the arrow keys", () => {
    expect(stepIndex(0, -1, 3)).toBe(2);
    expect(stepIndex(2, 1, 3)).toBe(0);
    const go = vi.fn();
    mount(<MediaViewer index={0} onIndex={go} onClose={() => {}} filmstrip items={[
      { kind: "image", src: "a.png", title: "A red door", meta: "GPT Image 2 · 1024×1024" }, { kind: "image", src: "b.png", title: "A blue door" },
    ]} />);
    expect(document.querySelector("dialog")?.open).toBe(true);
    expect(document.querySelector(".ui-media-count")?.textContent).toBe("1 of 2");
    press("ArrowRight", document.querySelector("dialog"));
    expect(go).toHaveBeenCalledWith(1);
    expect(document.querySelectorAll(".ui-media-strip [role=option]")).toHaveLength(2);
  });
  it("puts the caller's own actions in the header", () => {
    mount(<MediaViewer index={0} onIndex={() => {}} onClose={() => {}} items={[{ kind: "image", src: "a.png", title: "A red door" }]}
      actions={<button type="button" className="ui-media-button" aria-label="Copy image" />} />);
    expect(document.querySelector(".ui-media-header [aria-label='Copy image']")).not.toBeNull();
  });
});

describe("small pieces", () => {
  it("empty state is one line and one action", () => {
    expect(renderToStaticMarkup(<EmptyState action={<button>New</button>}>No workflows yet.</EmptyState>))
      .toBe('<div class="ui-empty" data-layout="list"><p>No workflows yet.</p><button>New</button></div>');
  });
  it("settings rows label their control by the title", () => {
    const html = renderToStaticMarkup(<SettingsSection title="Voice"><SettingsRow title="Read replies aloud" controlId="read"><input id="read" /></SettingsRow></SettingsSection>);
    expect(html).toContain('<label class="settings-row-title"');
    expect(html).toContain('for="read"');
    expect(html).toContain('class="settings-card"');
  });
  it("status dots carry words; badges are counts, hidden at zero and capped", () => {
    expect(renderToStaticMarkup(<StatusDot status="waiting">Needs you</StatusDot>)).toContain('data-status="waiting"');
    expect(renderToStaticMarkup(<Badge count={0} />)).toBe("");
    expect(renderToStaticMarkup(<Badge count={120} />)).toContain(">99+<");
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
