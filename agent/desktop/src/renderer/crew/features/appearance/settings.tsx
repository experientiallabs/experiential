import { useEffect, useId, useState } from "react";
import type { AppearancePrefs, AppearanceStatus } from "../../../../main/crew-features/appearance/index.js";
import type { ChatWidth, InterfaceFont, TextSize, ThemeId, WindowFrame } from "../../../../main/crew-features/appearance/prefs.js";
import { openSettings } from "../../../components/SettingsDialog.js";
import { Button, Kbd, Segmented, Select, SettingsRow, SettingsSection, shortcutKeys, Switch } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { problemOf } from "../shell/api.js";
import { accept, appearance, useAppearance } from "./api.js";
import { acceleratorOf, formatAccelerator } from "./keys.js";

/** Mutually exclusive choices shown at once; the choice shows at once and the saved value replaces it when the host answers. */
function Segment<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: ReadonlyArray<{ value: T; label: string }>; onChange: (value: T) => void }) {
  const [shown, setShown] = useState(value);
  useEffect(() => setShown(value), [value]);
  return <Segmented label={label} value={shown} options={options} onChange={(next) => { setShown(next); onChange(next); }} />;
}

/** A settings row with the one switch, named by its title. */
function SwitchSetting({ title, description, checked, onChange }: { title: string; description?: string; checked: boolean; onChange: (value: boolean) => void }) {
  const id = useId();
  // Shown at once; the saved value replaces it when the host answers (a refused change reads back).
  const [shown, setShown] = useState(checked);
  useEffect(() => setShown(checked), [checked]);
  return <SettingsRow title={title} description={description} controlId={id}>
    <Switch id={id} checked={shown} onChange={(event) => { setShown(event.target.checked); onChange(event.target.checked); }} />
  </SettingsRow>;
}

/** A shortcut as one keycap per key. */
function Keys({ accelerator, mac }: { accelerator: string; mac: boolean }) {
  return <span className="crew-appearance-keycaps">{shortcutKeys(formatAccelerator(accelerator, mac)).map((key, index) => <Kbd key={index}>{key}</Kbd>)}</span>;
}

function ShortcutRow({ status, report }: { status: AppearanceStatus; report: (problem: string) => void }) {
  const t = useT();
  const mac = status.platform === "darwin";
  const [recording, setRecording] = useState(false);
  const current = status.prefs.globalShortcut;
  const save = (accelerator: string | null) => void appearance.setGlobalShortcut(accelerator).then((next) => { accept(next); report(""); }, (error) => report(problemOf(error)));
  return <SettingsRow title={t("appearance.shortcut.title")} description={status.shortcutProblem ?? undefined}>
    {recording
      ? <Button className="crew-appearance-recording" autoFocus onBlur={() => setRecording(false)}
        onKeyDown={(event) => {
          event.preventDefault();
          if (event.key === "Escape") { setRecording(false); return; }
          const accelerator = acceleratorOf(event.nativeEvent, mac);
          if (!accelerator) return;
          setRecording(false);
          save(accelerator);
        }}>{t("appearance.shortcut.recording")}</Button>
      : current ? <Keys accelerator={current} mac={mac} /> : <span className="settings-value">{t("appearance.shortcut.off")}</span>}
    {!recording && <Button onClick={() => setRecording(true)}>{t("appearance.shortcut.record")}</Button>}
    {!recording && current && <Button onClick={() => save(null)}>{t("appearance.shortcut.turnOff")}</Button>}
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
  const fonts: Array<{ value: InterfaceFont; label: string }> = [
    { value: "geist", label: t("appearance.font.geist") }, { value: "system", label: t("appearance.font.system") }, { value: "mono", label: t("appearance.font.mono") },
  ];
  return <>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <SettingsSection title={t("appearance.theme.group")}>
      <SettingsRow title={t("appearance.theme.title")} description={t("appearance.theme.hint")}>
        <Select label={t("appearance.theme.title")} value={prefs.theme} options={themes} onChange={(value) => change({ theme: value })} />
      </SettingsRow>
      <SettingsRow title={t("appearance.theme.customTitle")} description={t("appearance.theme.customHint")}>
        <Button onClick={() => run(appearance.importTheme())}>{t("appearance.theme.import")}</Button>
        {theme && <Button onClick={() => run(appearance.removeTheme())}>{t("appearance.theme.remove")}</Button>}
      </SettingsRow>
      <SettingsRow title={t("appearance.font.title")}>
        <Select label={t("appearance.font.title")} value={prefs.font} onChange={(font) => change({ font })} options={fonts} />
      </SettingsRow>
    </SettingsSection>
    <SettingsSection title={t("appearance.chat.group")}>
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
      <SwitchSetting title={t("appearance.chat.botColor")} description={t("appearance.chat.botColorHint")} checked={prefs.botColorBubbles} onChange={(botColorBubbles) => change({ botColorBubbles })} />
      <SwitchSetting title={t("appearance.chat.showSteps")} description={t("appearance.chat.showStepsHint")} checked={prefs.showSteps} onChange={(showSteps) => change({ showSteps })} />
    </SettingsSection>
    <SettingsSection title={t("appearance.frame.group")}>
      <SettingsRow title={t("appearance.frame.title")} description={t(mac ? "appearance.frame.hintMac" : "appearance.frame.hint")}>
        <Segment<WindowFrame> label={t("appearance.frame.title")} value={prefs.windowFrame} onChange={(windowFrame) => change({ windowFrame })} options={[
          { value: "standard", label: t("appearance.frame.standard") }, { value: "compact", label: t("appearance.frame.compact") },
        ]} />
      </SettingsRow>
      {status.frameNeedsRestart && <SettingsRow title={t("appearance.frame.restartTitle")} description={t("appearance.frame.restartHint")}>
        <Button variant="primary" onClick={() => void appearance.restart().catch((error) => setProblem(problemOf(error)))}>{t("appearance.frame.restart")}</Button>
      </SettingsRow>}
    </SettingsSection>
    <SettingsSection title={t("appearance.typing.group")}>
      <SwitchSetting title={t("appearance.spellcheck")} checked={prefs.spellcheck} onChange={(spellcheck) => change({ spellcheck })} />
    </SettingsSection>
    <SettingsSection title={t("appearance.shortcut.group")}>
      <ShortcutRow status={status} report={setProblem} />
      <SettingsRow title={t("tour.shortcuts")}>
        <Button onClick={() => openSettings("crew-help")}>{t("tour.help")}</Button>
      </SettingsRow>
    </SettingsSection>
  </>;
}
