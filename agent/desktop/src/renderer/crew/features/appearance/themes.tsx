import { useState } from "react";
import type { AppearanceStatus, CustomTheme } from "../../../../main/crew-features/appearance/index.js";
import { isThemeValue, THEME_TOKENS, type ThemeToken } from "../../../../main/crew-features/appearance/theme.js";
import { Button, Dialog, Select, SettingsRow } from "../../../ui/index.js";
import { requestChat } from "../../chat/commands-bus.js";
import { useT } from "../../locales/use-locale.js";
import { problemOf } from "../shell/api.js";
import { accept, appearance } from "./api.js";
import { PaletteBrowser } from "./palette-browser.js";

/** The color tokens the window paints with now (the built-in theme's or the custom one's), as a theme to start from. */
export function currentTokens(root: HTMLElement = document.documentElement): CustomTheme["tokens"] {
  const style = getComputedStyle(root);
  return Object.fromEntries(THEME_TOKENS.flatMap((token) => { const value = style.getPropertyValue(token).trim(); return isThemeValue(value) ? [[token, value]] : []; }));
}

/** One custom theme's name and colors, each token a field checked as it is typed. */
function ThemeEditor({ start, close, saved }: { start: CustomTheme; close(): void; saved(status: AppearanceStatus): void }) {
  const t = useT();
  const [name, setName] = useState(start.name);
  const [tokens, setTokens] = useState<Record<string, string>>({ ...start.tokens });
  const [problem, setProblem] = useState("");
  const bad = THEME_TOKENS.filter((token) => tokens[token] !== undefined && tokens[token] !== "" && !isThemeValue(tokens[token]!));
  const save = () => {
    const kept = Object.fromEntries(Object.entries(tokens).filter(([, value]) => value.trim())) as Partial<Record<ThemeToken, string>>;
    void appearance.saveTheme({ name: name.trim(), tokens: kept }).then((status) => { saved(status); close(); }, (error) => setProblem(problemOf(error)));
  };
  return <Dialog title={t("appearance.theme.editTitle")} width="wide" onClose={close} onSubmit={save} closeLabel={t("crew.editor.close")}
    footer={<><Button onClick={close}>{t("common.cancel")}</Button><Button type="submit" variant="primary" disabled={bad.length > 0}>{t("common.save")}</Button></>}>
    <div className="crew-fields">
      <label className="crew-field">{t("shellui.settings.row.name")}<input value={name} maxLength={40} onChange={(event) => setName(event.target.value)} /></label>
      <div className="crew-theme-tokens">
        {THEME_TOKENS.map((token) => <label key={token} className="crew-theme-token">
          <span className="crew-theme-swatch" style={{ background: isThemeValue(tokens[token] ?? "") ? tokens[token] : "transparent" }} aria-hidden="true" />
          <code>{token}</code>
          <input aria-label={token} aria-invalid={bad.includes(token) || undefined} value={tokens[token] ?? ""} spellCheck={false}
            onChange={(event) => setTokens((current) => ({ ...current, [token]: event.target.value }))} />
        </label>)}
      </div>
      {bad.length > 0 && <p role="alert" className="text-xs text-danger">{t("appearance.theme.badValues", { tokens: bad.join(", ") })}</p>}
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    </div>
  </Dialog>;
}

/**
 * The custom theme's controls: start one from the theme in use (Duplicate), Edit its colors, Export it,
 * Remove it (with Undo), go back to one of the last ten, or Import a file.
 */
export function ThemeTools({ status, report }: { status: AppearanceStatus; report(problem: string): void }) {
  const t = useT();
  const [editing, setEditing] = useState<CustomTheme | null>(null);
  const [browsing, setBrowsing] = useState(false);
  // Removing keeps the theme here for Undo (a toast would sit under the settings sheet).
  const [removed, setRemoved] = useState<CustomTheme | null>(null);
  const { theme, history, prefs } = status;
  const run = (action: Promise<AppearanceStatus | null>) => void action.then((next) => { accept(next); report(""); }, (error) => report(problemOf(error)));
  const usingCustom = prefs.theme === "custom" && theme;
  const builtInName = t(`appearance.theme.${prefs.theme === "custom" ? "default" : prefs.theme}`);
  const duplicate = () => setEditing({ name: usingCustom ? t("appearance.theme.copyOf", { name: theme.name || t("appearance.theme.custom") }) : t("appearance.theme.copyOf", { name: builtInName }), tokens: currentTokens() });
  const remove = () => {
    if (!theme) return;
    const removed = theme;
    void appearance.removeTheme().then((next) => { accept(next); report(""); setRemoved(removed); }, (error) => report(problemOf(error)));
  };
  const earlier = history.filter((entry) => JSON.stringify(entry) !== JSON.stringify(theme));
  return <>
    <SettingsRow title={t("shell2.palette.more")}>
      <Button onClick={() => setBrowsing(true)}>{t("shell2.palette.browse")}</Button>
    </SettingsRow>
    {browsing && <PaletteBrowser status={status} close={() => setBrowsing(false)} report={report} />}
    <SettingsRow title={t("appearance.theme.customTitle")} description={t("appearance.theme.customHint")}>
      <Button onClick={duplicate}>{t("appearance.theme.duplicate")}</Button>
      {theme && <Button onClick={() => setEditing(theme)}>{t("appearance.theme.edit")}</Button>}
      {theme && <Button onClick={() => void appearance.exportTheme().then((path) => { if (path) requestChat({ type: "toast", text: t("appearance.theme.exported") }); }, (error) => report(problemOf(error)))}>{t("appearance.theme.export")}</Button>}
      <Button onClick={() => run(appearance.importTheme())}>{t("appearance.theme.import")}</Button>
      {theme && <Button onClick={remove}>{t("appearance.theme.remove")}</Button>}
    </SettingsRow>
    {removed && !theme && <p role="status" className="settings-lede">{t("appearance.theme.removed")}{" "}
      <button type="button" className="ui-link" onClick={() => { const back = removed; setRemoved(null); run(appearance.saveTheme(back)); }}>{t("ui.undo")}</button></p>}
    {earlier.length > 0 && <SettingsRow title={t("appearance.theme.earlier")}>
      <Select label={t("appearance.theme.earlier")} value={null} placeholder={t("appearance.theme.earlierPick")}
        options={earlier.map((entry, index) => ({ value: String(index), label: entry.name || t("appearance.theme.custom") }))}
        onChange={(value) => run(appearance.saveTheme(earlier[Number(value)]!))} />
    </SettingsRow>}
    {editing && <ThemeEditor start={editing} close={() => setEditing(null)} saved={(next) => { accept(next); report(""); }} />}
  </>;
}
