import { useEffect, useState, useSyncExternalStore, type FormEvent } from "react";
import { crewColors, type CrewChat } from "../../../../shared.js";
import { BrandMark } from "../../../components/BrandMark.js";
import { ModelPicker } from "../../../components/ModelPicker.js";
import { SetupFlow } from "../../../components/setup/SetupFlow.js";
import { Button, Dialog, ModelName, RadioGroup } from "../../../ui/index.js";
import { BotAvatar } from "../../Avatar.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { starterBots, starterChannel } from "../../starters.js";
import { kindsOf, unlockDiscovered } from "../setup/discovery-seam.js";
import { problemOf, shell, useShellStatus } from "./api.js";
import { SwitchRow } from "./controls.js";

/**
 * How the first run goes: the start screen (fresh or an import), then one welcome screen (your name and
 * how the app keeps you in the loop), then a first bot when none came in. The last step opens the chat.
 */
type Step = "start" | "name" | "bot";

/** Whether the first-run setup is on screen; Crew's empty page stays hidden behind it. */
let shown = false;
const listeners = new Set<() => void>();
const setShown = (value: boolean) => { if (shown === value) return; shown = value; for (const listener of listeners) listener(); };
export function useOnboardingShown(): boolean {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => { listeners.delete(listener); }; }, () => shown);
}

/** First-run setup on an empty profile: how to start (fresh or brought in), a welcome with your name and permissions, then a first bot or the ready crew. */
export function Onboarding({ view }: { view: CrewView }) {
  const { status } = useShellStatus();
  const [open, setOpen] = useState(false);
  // Shown once the account is connected (models are needed for a bot); stays open until finished.
  useEffect(() => { if (status?.onboarding.needed && view.state.connected) setOpen(true); }, [status?.onboarding.needed, view.state.connected]);
  useEffect(() => { setShown(open && !!status); return () => setShown(false); }, [open, !!status]);
  if (!open || !status) return null;
  return <OnboardingDialog view={view} suggestedName={status.onboarding.suggestedName} loginSupported={status.loginSupported} done={() => setOpen(false)} />;
}

/** The first bot's name until the person types another (a sample name, the same in every language). */
const FIRST_BOT_NAME = "Nova";
const randomColor = () => crewColors[Math.floor(Math.random() * crewColors.length)]!;

function OnboardingDialog({ view, suggestedName, loginSupported, done }: { view: CrewView; suggestedName: string; loginSupported: boolean; done: () => void }) {
  const t = useT();
  const [step, setStep] = useState<Step>("start");
  const [userName, setUserName] = useState(suggestedName);
  const [mode, setMode] = useState<"crew" | "bot">("bot");
  const defaultModel = view.state.models.find((model) => model.id === "experiential-large")?.id ?? view.state.models[0]?.id ?? "";
  // The color is picked for the person (it stays editable in the bot's settings); the model stays on the recommended one unless changed.
  // The name is filled in so Create works at once; a person who wants another types over it.
  const [bot, setBot] = useState({ name: FIRST_BOT_NAME, role: "", model: defaultModel, color: randomColor() });
  const [changingModel, setChangingModel] = useState(false);
  const [nameError, setNameError] = useState("");
  const [created, setCreated] = useState<CrewChat | null>(null);
  // An import that brought bots in skips the first-bot step.
  const [importedBots, setImportedBots] = useState(false);
  const [permissions, setPermissions] = useState({ notifications: true, openAtLogin: false, keepAwake: true });
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const steps: Step[] = importedBots ? ["name"] : ["name", "bot"];
  const last = step === steps.at(-1);
  useEffect(() => { if (!bot.model && defaultModel) setBot((current) => ({ ...current, model: defaultModel })); }, [defaultModel]);

  async function createFirst(): Promise<CrewChat> {
    if (created) return created;
    if (mode === "crew") {
      const bots = [];
      for (const starter of starterBots) bots.push(await window.desktop.crew.saveBot(null, { ...starter, model: defaultModel }));
      const lead = bots.find((entry) => entry.name === starterChannel.lead)!;
      const channel = await window.desktop.crew.saveChannel(null, { name: starterChannel.name, leadId: lead.id, memberIds: bots.filter((entry) => entry.id !== lead.id).map((entry) => entry.id) });
      await unlockDiscovered(["bots", "channels"]);
      return { kind: "channel", id: channel.id };
    }
    const saved = await window.desktop.crew.saveBot(null, { name: bot.name.trim(), role: bot.role.trim(), personality: "", model: bot.model, color: bot.color });
    await unlockDiscovered(["bots"]);
    return { kind: "bot", id: saved.id };
  }
  async function next(event: FormEvent) {
    event.preventDefault();
    setProblem("");
    if (step === "bot" && mode === "bot" && !bot.name.trim()) { setNameError(t("shellui.identity.nameRequired")); return; }
    setBusy(true);
    try {
      if (!last) { setStep("bot"); return; }
      const first = step === "bot" ? await createFirst() : created;
      if (first) setCreated(first);
      await shell.finishOnboarding({ userName: userName.trim(), ...permissions });
      await view.refresh();
      if (first) view.select(first);
      done();
    } catch (error) { setProblem(problemOf(error)); }
    finally { setBusy(false); }
  }
  // Closing setup skips it: the app keeps its own defaults; nothing is turned on here.
  async function skip() {
    // Past the welcome screen its switches were seen and kept, so they apply.
    try { await shell.finishOnboarding({ userName: userName.trim(), ...step === "bot" ? permissions : {} }); await view.refresh(); if (created) view.select(created); }
    catch (error) { setProblem(problemOf(error)); return; }
    done();
  }
  if (step === "start") {
    return <SetupFlow crew fresh closeLabel={t("shellui.onboarding.skip")} onFresh={() => setStep("name")} onClose={() => void skip()} onDone={() => setStep("name")}
      openBot={(id) => setCreated({ kind: "bot", id })}
      onImported={async (result) => {
        await unlockDiscovered(kindsOf(result));
        await view.refresh();
        if (result.firstBot) { setImportedBots(true); setCreated((current) => current ?? { kind: "bot", id: result.firstBot! }); }
      }} />;
  }
  const index = steps.indexOf(step);
  const title = step === "name" ? t("onboarding.welcome") : t("onboarding.botTitle");
  const lede = step === "name" ? t("onboarding.welcomeLine") : t("onboarding.botLine");
  return <Dialog title={title} closeLabel={t("shellui.onboarding.skip")} onClose={() => void skip()} onSubmit={(event) => void next(event)} dirty className="crew-onboarding"
    footer={<>
      <span className="crew-onboarding-step">{t("onboarding.step", { step: index + 1, total: steps.length })}</span>
      <span className="flex-1" />
      {index > 0 && !created && <Button onClick={() => setStep(steps[index - 1]!)}>{t("common.back")}</Button>}
      <Button type="submit" variant="primary" disabled={busy || (step === "bot" && !defaultModel)}>
        {step === "bot" ? (mode === "crew" ? t("onboarding.createCrew") : t("onboarding.createBot")) : last ? t("onboarding.finish") : t("common.continue")}
      </Button>
    </>}>
    <div className="crew-onboarding-body">
      {step === "name" && <BrandMark className="crew-onboarding-mark" />}
      <p className="crew-onboarding-lede">{lede}</p>
      {step === "name" && <label className="crew-field">{t("onboarding.nameLabel")}
        <input value={userName} maxLength={60} autoFocus onChange={(event) => setUserName(event.target.value)} placeholder={t("onboarding.namePlaceholder")} />
      </label>}
      {step === "bot" && <>
        <RadioGroup<"bot" | "crew"> className="crew-onboarding-choice" label={t("onboarding.botTitle")} value={mode} onChange={setMode} options={[
          { value: "bot", label: t("onboarding.oneBot"), description: t("onboarding.oneBotLine") },
          { value: "crew", label: t("onboarding.readyCrew"), description: t("onboarding.readyCrewLine", { names: starterBots.map((entry) => entry.name).join(", ") }) },
        ]} />
        {mode === "bot" && <div className="crew-fields crew-onboarding-fields">
          <div className="flex items-center gap-4">
            <BotAvatar bot={{ name: bot.name || "?", color: bot.color }} size={36} />
            <label className="crew-field flex-1">{t("onboarding.botName")}
              <input value={bot.name} maxLength={40} autoFocus onFocus={(event) => event.currentTarget.select()} placeholder="Nova" aria-invalid={!!nameError} aria-describedby={nameError ? "onboarding-name-error" : undefined}
                onChange={(event) => { setBot({ ...bot, name: event.target.value }); setNameError(""); }} />
              {nameError && <span id="onboarding-name-error" className="crew-field-error" role="alert">{nameError}</span>}
            </label>
          </div>
          <label className="crew-field">{t("onboarding.botRole")}<input value={bot.role} maxLength={80} placeholder={t("onboarding.botRolePlaceholder")} onChange={(event) => setBot({ ...bot, role: event.target.value })} /></label>
          {changingModel
            ? <div className="crew-field">{t("onboarding.botModel")}<ModelPicker models={view.state.models} promotionStatus={view.state.promotionStatus} value={bot.model} onChange={(model) => setBot({ ...bot, model })} disabled={!view.state.models.length} /></div>
            : <div className="flex items-center gap-2 text-body"><span className="text-muted">{t("onboarding.botModel")}</span>{bot.model && <ModelName id={bot.model} />}
              <Button size="sm" variant="ghost" onClick={() => setChangingModel(true)} disabled={!view.state.models.length}>{t("setup.bot.changeModel")}</Button></div>}
        </div>}
      </>}
      {step === "name" && <div className="settings-card crew-onboarding-switches">
        <SwitchRow title={t("onboarding.notify")} description={t("onboarding.notifyLine")} checked={permissions.notifications} onChange={(notifications) => setPermissions({ ...permissions, notifications })} />
        <SwitchRow title={t("system.keepAwake")} description={t("onboarding.keepAwakeLine")} checked={permissions.keepAwake} onChange={(keepAwake) => setPermissions({ ...permissions, keepAwake })} />
        {loginSupported && <SwitchRow title={t("system.openAtLogin")} description={t("system.openAtLoginHint")} checked={permissions.openAtLogin} onChange={(openAtLogin) => setPermissions({ ...permissions, openAtLogin })} />}
      </div>}
      {problem && <p role="alert" className="connector-problem">{problem}</p>}
    </div>
  </Dialog>;
}
