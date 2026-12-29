// @vitest-environment happy-dom
import { expect, it } from "vitest";
import { harvestRows } from "./SettingsDialog.js";

it("reads a drawn section's row titles, headings, labels and options once each, never a row's whole text or its own name", () => {
  const node = document.createElement("div");
  node.innerHTML = `
    <section class="settings-group"><h4>Theme</h4>
      <div class="settings-row"><div class="settings-row-copy"><div class="settings-row-title">Colors</div><p>Follows light or dark.</p></div></div>
      <label class="settings-row"><div class="settings-row-copy"><p class="settings-row-title">Custom theme</p></div><input /></label>
      <div class="ui-segmented"><button>Narrow</button><button>Wide</button></div>
      <input type="checkbox" role="switch" aria-label="Spellcheck" />
      <div class="settings-row-title">Appearance</div>
      <div class="settings-row-title">Colors</div>
      <label>${"x".repeat(80)}</label>
    </section>`;
  expect(harvestRows(node, "Appearance")).toEqual(["Theme", "Colors", "Custom theme", "Narrow", "Wide", "Spellcheck"]);
});
