import { useEffect, useId, useState } from "react";
import type { AppearancePrefs, AppearanceStatus } from "../../../../main/crew-features/appearance/index.js";
import type { ChatWidth, TextSize, ThemeId, WindowFrame } from "../../../../main/crew-features/appearance/prefs.js";
import { SettingsGroup, SettingsRow } from "../../../components/SettingsSections.js";
import { useT } from "../../locales/use-locale.js";
import { problemOf } from "../shell/api.js";
import { Select, SwitchRow } from "../shell/controls.js";
import { accept, appearance, useAppearance } from "./api.js";
import { acceleratorOf, formatAccelerator } from "./keys.js";

/** A row of mutually exclusive choices, the same control as General's System/Light/Dark. */
function Segment<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: ReadonlyArray<{ value: T; label: string }>; onChange: (value: T) => void }) {
  const name = useId();
  // The choice shows at once; the saved value replaces it when the host answers.
  const [shown, setShown] = useState(value);
  useEffect(() => setShown(value), [value]);
  return <div className="appearance-options crew-appearance-segment" role="radiogroup" aria-label={label}>
    {options.map((option) => <label key={option.value} className="appearance-choice">
      <input type="radio" name={name} value={option.value} checked={shown === option.value} onChange={() => { setShown(option.value); onChange(option.value); }} />
      <span>{option.label}</span>
    </label>)}
  </div>;
}

const IN_WINDOW: ReadonlyArray<{ key: string; accelerator: string }> = [
  { key: "appearance.shortcut.newBot", accelerator: "CmdOrCtrl+N" },
  { key: "appearance.shortcut.newChannel", accelerator: "CmdOrCtrl+Shift+N" },
  { key: "appearance.shortcut.jump", accelerator: "CmdOrCtrl+1" },
  { key: "appearance.shortcut.cycle", accelerator: "CmdOrCtrl+Alt+Down" },
  { key: "appearance.shortcut.sidebar", accelerator: "CmdOrCtrl+Alt+S" },
  { key: "appearance.shortcut.find", accelerator: "CmdOrCtrl+F" },
];

function ShortcutRow({ status, report }: { status: AppearanceStatus; report: (problem: string) => void }) {
  const t = useT();
  const mac = status.platform === "darwin";
  const [recording, setRecording] = useState(false);
  const current = status.prefs.globalShortcut;
  const save = (accelerator: string | null) => void appearance.setGlobalShortcut(accelerator).then((next) => { accept(next); report(""); }, (error) => report(problemOf(error)));
  return <SettingsRow title={t("appearance.shortcut.title")} description={status.shortcutProblem ?? undefined}>
    <div className="crew-appearance-keys">
      {recording
        ? <button type="button" className="button crew-appearance-recording" autoFocus onBlur={() => setRecording(false)}
          onKeyDown={(event) => {
            event.preventDefault();
            if (event.key === "Escape") { setRecording(false); return; }
            const accelerator = acceleratorOf(event.nativeEvent, mac);
            if (!accelerator) return;
            setRecording(false);
            save(accelerator);
          }}>{t("appearance.shortcut.recording")}</button>
        : <kbd>{current ? formatAccelerator(current, mac) : t("appearance.shortcut.off")}</kbd>}
      {!recording && <button type="button" className="button" onClick={() => setRecording(true)}>{t("appearance.shortcut.record")}</button>}
      {!recording && current && <button type="button" className="button" onClick={() => save(null)}>{t("appearance.shortcut.turnOff")}</button>}
    </div>
  </SettingsRow>;
}

/** Crew's Appearance section: themes, chats, typing and keyboard shortcuts. */
export function AppearanceSettings() {
  const t = useT();
  const status = useAppearance();
  const [problem, setProblem] = useState("");
  if (!status) return null;
  const { prefs, theme } = status;
  const run = (action: Promise<AppearanceStatus | null>) => void action.then((next) => { accept(next); setProblem(""); }, (error) => setProblem(problemOf(error)));
  const change = (value: Partial<Omit<AppearancePrefs, "globalShortcut">>) => run(appearance.change(value));
  const themes: Array<{ value: ThemeId; label: string }> = [
    { value: "default", label: t("appearance.theme.default") }, { value: "graphite", label: t("appearance.theme.graphite") },
    { value: "paper", label: t("appearance.theme.paper") }, { value: "contrast", label: t("appearance.theme.contrast") },
    ...theme ? [{ value: "custom" as const, label: theme.name ? t("appearance.theme.customNamed", { name: theme.name }) : t("appearance.theme.custom") }] : [],
  ] as const;
  const mac = status.platform === "darwin";
  return <>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <SettingsGroup title={t("appearance.theme.group")}>
      <SettingsRow title={t("appearance.theme.title")} description={t("appearance.theme.hint")}>
        <Select label={t("appearance.theme.title")} value={prefs.theme} options={themes} onChange={(value) => change({ theme: value })} />
      </SettingsRow>
      <SettingsRow title={t("appearance.theme.customTitle")} description={t("appearance.theme.customHint")}>
        <div className="crew-appearance-keys">
          <button type="button" className="button" onClick={() => run(appearance.importTheme())}>{t("appearance.theme.import")}</button>
          {theme && <button type="button" className="button" onClick={() => run(appearance.removeTheme())}>{t("appearance.theme.remove")}</button>}
        </div>
      </SettingsRow>
      <SettingsRow title={t("appearance.font.title")}>
        <Select label={t("appearance.font.title")} value={prefs.font} onChange={(font) => change({ font })} options={[
          { value: "geist", label: t("appearance.font.geist") }, { value: "system", label: t("appearance.font.system") }, { value: "mono", label: t("appearance.font.mono") },
        ]} />
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title={t("appearance.chat.group")}>
      <SettingsRow title={t("appearance.chat.width")}>
        <Segment<ChatWidth> label={t("appearance.chat.width")} value={prefs.chatWidth} onChange={(chatWidth) => change({ chatWidth })} options={[
          { value: "narrow", label: t("appearance.chat.narrow") }, { value: "standard", label: t("appearance.chat.standard") }, { value: "wide", label: t("appearance.chat.wide") },
        ]} />
      </SettingsRow>
      <SettingsRow title={t("appearance.chat.textSize")}>
        <Segment<TextSize> label={t("appearance.chat.textSize")} value={prefs.textSize} onChange={(textSize) => change({ textSize })} options={[
          { value: "small", label: t("appearance.chat.small") }, { value: "default", label: t("appearance.chat.default") }, { value: "large", label: t("appearance.chat.large") },
        ]} />
      </SettingsRow>
      <SwitchRow title={t("appearance.chat.botColor")} description={t("appearance.chat.botColorHint")} checked={prefs.botColorBubbles} onChange={(botColorBubbles) => change({ botColorBubbles })} />
      <SwitchRow title={t("appearance.chat.showSteps")} description={t("appearance.chat.showStepsHint")} checked={prefs.showSteps} onChange={(showSteps) => change({ showSteps })} />
    </SettingsGroup>
    <SettingsGroup title={t("appearance.frame.group")}>
      <SettingsRow title={t("appearance.frame.title")} description={t(mac ? "appearance.frame.hintMac" : "appearance.frame.hint")}>
        <Segment<WindowFrame> label={t("appearance.frame.title")} value={prefs.windowFrame} onChange={(windowFrame) => change({ windowFrame })} options={[
          { value: "standard", label: t("appearance.frame.standard") }, { value: "compact", label: t("appearance.frame.compact") },
        ]} />
      </SettingsRow>
      {status.frameNeedsRestart && <SettingsRow title={t("appearance.frame.restartTitle")} description={t("appearance.frame.restartHint")}>
        <button type="button" className="button primary" onClick={() => void appearance.restart().catch((error) => setProblem(problemOf(error)))}>{t("appearance.frame.restart")}</button>
      </SettingsRow>}
    </SettingsGroup>
    <SettingsGroup title={t("appearance.typing.group")}>
      <SwitchRow title={t("appearance.spellcheck")} checked={prefs.spellcheck} onChange={(spellcheck) => change({ spellcheck })} />
    </SettingsGroup>
    <SettingsGroup title={t("appearance.shortcut.group")}>
      <ShortcutRow status={status} report={setProblem} />
    </SettingsGroup>
    <SettingsGroup title={t("appearance.shortcut.list")}>
      {IN_WINDOW.map((entry) => <SettingsRow key={entry.key} title={t(entry.key)}><kbd className="crew-appearance-kbd">{formatAccelerator(entry.accelerator, mac)}</kbd></SettingsRow>)}
    </SettingsGroup>
  </>;
}
