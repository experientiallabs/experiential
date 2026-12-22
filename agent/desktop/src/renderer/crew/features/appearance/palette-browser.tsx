import type { AppearanceStatus } from "../../../../main/crew-features/appearance/index.js";
import { Button, Dialog } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { problemOf } from "../shell/api.js";
import { accept, appearance } from "./api.js";
import { PALETTES, type Palette } from "./palettes.js";

/** A small picture of a palette: its background, a surface with two lines of text, and the accent. */
function Preview({ palette }: { palette: Palette }) {
  const tokens = palette.tokens;
  return <span className="crew-palette-preview" aria-hidden="true" style={{ background: tokens["--color-background"] }}>
    <span className="crew-palette-surface" style={{ background: tokens["--color-surface"], borderColor: tokens["--color-line"] }}>
      <span className="crew-palette-text" style={{ background: tokens["--color-ink"] }} />
      <span className="crew-palette-text crew-palette-text-short" style={{ background: tokens["--color-muted"] }} />
    </span>
    <span className="crew-palette-dot" style={{ background: tokens["--color-accent"] }} />
  </span>;
}

/**
 * The theme browser: every extra palette as a picture, each a light and dark pair (the picture shows
 * the side in use). Choosing one makes it the custom theme at once, so it can still be edited,
 * exported or removed with Undo.
 */
export function PaletteBrowser({ status, close, report }: { status: AppearanceStatus; close(): void; report(problem: string): void }) {
  const t = useT();
  const inUse = status.prefs.theme === "custom" ? status.theme?.name : undefined;
  const use = (palette: Palette) => {
    const name = t(`appearance.palette.${palette.id}`);
    void appearance.saveTheme({ name, tokens: palette.tokens }).then((next) => { accept(next); report(""); }, (error) => report(problemOf(error)));
  };
  return <Dialog title={t("shell2.palette.title")} width="wide" onClose={close} closeLabel={t("crew.editor.close")}
    footer={<Button variant="primary" onClick={close}>{t("shell2.palette.done")}</Button>}>
    <div className="crew-palette-grid" role="group" aria-label={t("shell2.palette.title")}>
      {PALETTES.map((palette) => {
        const name = t(`appearance.palette.${palette.id}`);
        return <button key={palette.id} type="button" className="crew-palette" aria-pressed={inUse === name} onClick={() => use(palette)}>
          <Preview palette={palette} />
          <span className="crew-palette-name">{name}</span>
        </button>;
      })}
    </div>
  </Dialog>;
}
