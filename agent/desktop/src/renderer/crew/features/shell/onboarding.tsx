import { useEffect, useRef, useState, type FormEvent } from "react";
import type { PluginsApi } from "../../../../main/crew-features/plugins.js";
import { crewColors, type CrewChat, type CrewColor } from "../../../../shared.js";
import { BrandMark } from "../../../components/BrandMark.js";
import { ModelPicker } from "../../../components/ModelPicker.js";
import { BotAvatar } from "../../Avatar.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { starterBots, starterChannel } from "../../starters.js";
import { crewFeature } from "../../view.js";
import { AiAppsImport } from "../plugins/AiAppsImport.js";
import { problemOf, shell, useShellStatus } from "./api.js";
import { SwitchRow } from "./controls.js";

type Step = "name" | "bot" | "import" | "permissions";
const plugins = crewFeature<PluginsApi>("plugins");

/** Whether other AI apps on this computer have skills or MCP servers that are not here yet. */
async function aiAppsHaveNew(): Promise<boolean> {
  try {
    const groups = await plugins.aiApps();
    return groups.some((group) => [...group.skills, ...group.tools].some((item) => item.state === "new"));
  } catch { return false; }
}

/** First-run setup on an empty profile: the person's name, a first bot (or the ready crew), then permissions. */
export function Onboarding({ view }: { view: CrewView }) {
  const { status } = useShellStatus();
  const [open, setOpen] = useState(false);
  // Shown once the account is connected (models are needed for a bot); stays open until finished.
  useEffect(() => { if (status?.onboarding.needed && view.state.connected) setOpen(true); }, [status?.onboarding.needed, view.state.connected]);
  if (!open || !status) return null;
  return <OnboardingDialog view={view} suggestedName={status.onboarding.suggestedName} loginSupported={status.loginSupported} done={() => setOpen(false)} />;
}

function OnboardingDialog({ view, suggestedName, loginSupported, done }: { view: CrewView; suggestedName: string; loginSupported: boolean; done: () => void }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const [step, setStep] = useState<Step>("name");
  const [userName, setUserName] = useState(suggestedName);
  const [mode, setMode] = useState<"crew" | "bot">("bot");
  const defaultModel = view.state.models.find((model) => model.id === "experiential-large")?.id ?? view.state.models[0]?.id ?? "";
  const [bot, setBot] = useState<{ name: string; role: string; model: string; color: CrewColor }>({ name: "", role: "", model: defaultModel, color: crewColors[0] });
  const [created, setCreated] = useState<CrewChat | null>(null);
  const [permissions, setPermissions] = useState({ notifications: true, openAtLogin: false, keepAwake: true });
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  // The import step is offered only when another AI app has something new to bring in.
  const [offerImport, setOfferImport] = useState(false);
  const [imported, setImported] = useState(false);
  const steps: Step[] = offerImport ? ["name", "bot", "import", "permissions"] : ["name", "bot", "permissions"];
  useEffect(() => { if (!dialog.current?.open) dialog.current?.showModal(); }, []);
  useEffect(() => { let live = true; void aiAppsHaveNew().then((found) => { if (live) setOfferImport(found); }); return () => { live = false; }; }, []);
  useEffect(() => { if (!bot.model && defaultModel) setBot((current) => ({ ...current, model: defaultModel })); }, [defaultModel]);

  async function createFirst(): Promise<CrewChat> {
    if (created) return created;
    if (mode === "crew") {
      const bots = [];
      for (const starter of starterBots) bots.push(await window.desktop.crew.saveBot(null, { ...starter, model: defaultModel }));
      const lead = bots.find((entry) => entry.name === starterChannel.lead)!;
      const channel = await window.desktop.crew.saveChannel(null, { name: starterChannel.name, leadId: lead.id, memberIds: bots.filter((entry) => entry.id !== lead.id).map((entry) => entry.id) });
      return { kind: "channel", id: channel.id };
    }
    const saved = await window.desktop.crew.saveBot(null, { name: bot.name.trim(), role: bot.role.trim(), personality: "", model: bot.model, color: bot.color });
    return { kind: "bot", id: saved.id };
  }
  async function next(event: FormEvent) {
    event.preventDefault();
    setProblem("");
    setBusy(true);
    try {
      if (step === "name") setStep("bot");
      else if (step === "bot") { setCreated(await createFirst()); setStep(offerImport ? "import" : "permissions"); }
      else if (step === "import") setStep("permissions");
      else {
        await shell.finishOnboarding({ userName: userName.trim(), ...permissions });
        await view.refresh();
        if (created) view.select(created);
        dialog.current?.close();
        done();
      }
    } catch (error) { setProblem(problemOf(error)); }
    finally { setBusy(false); }
  }
  const index = steps.indexOf(step);
  return <dialog ref={dialog} className="crew-dialog crew-onboarding" aria-labelledby="crew-onboarding-title" onCancel={(event) => event.preventDefault()}>
    <form onSubmit={(event) => void next(event)}>
      <div className="crew-onboarding-body">
        <div className="crew-onboarding-top"><BrandMark className="h-8 w-8" /><span className="crew-onboarding-step">{t("onboarding.step", { step: index + 1, total: steps.length })}</span></div>
        {step === "name" && <>
          <h2 id="crew-onboarding-title">{t("onboarding.welcome")}</h2>
          <p>{t("onboarding.welcomeLine")}</p>
          <label className="crew-field">{t("onboarding.nameLabel")}
            <input value={userName} maxLength={60} autoFocus onChange={(event) => setUserName(event.target.value)} placeholder={t("onboarding.namePlaceholder")} />
          </label>
        </>}
        {step === "bot" && <>
          <h2 id="crew-onboarding-title">{t("onboarding.botTitle")}</h2>
          <p>{t("onboarding.botLine")}</p>
          <div className="crew-onboarding-choice" role="radiogroup" aria-label={t("onboarding.botTitle")}>
            <label data-checked={mode === "bot" || undefined}><input type="radio" name="first" checked={mode === "bot"} onChange={() => setMode("bot")} />
              <span><strong>{t("onboarding.oneBot")}</strong><small>{t("onboarding.oneBotLine")}</small></span></label>
            <label data-checked={mode === "crew" || undefined}><input type="radio" name="first" checked={mode === "crew"} onChange={() => setMode("crew")} />
              <span><strong>{t("onboarding.readyCrew")}</strong><small>{t("onboarding.readyCrewLine", { names: starterBots.map((entry) => entry.name).join(", ") })}</small></span></label>
          </div>
          {mode === "bot" && <div className="crew-fields crew-onboarding-fields">
            <div className="flex items-center gap-4">
              <BotAvatar bot={{ name: bot.name || "?", color: bot.color }} size={40} />
              <label className="crew-field flex-1">{t("onboarding.botName")}<input value={bot.name} maxLength={40} required autoFocus placeholder="Nova" onChange={(event) => setBot({ ...bot, name: event.target.value })} /></label>
            </div>
            <label className="crew-field">{t("onboarding.botRole")}<input value={bot.role} maxLength={80} placeholder={t("onboarding.botRolePlaceholder")} onChange={(event) => setBot({ ...bot, role: event.target.value })} /></label>
            <div className="crew-field">{t("onboarding.botModel")}<ModelPicker models={view.state.models} promotionStatus={view.state.promotionStatus} value={bot.model} onChange={(model) => setBot({ ...bot, model })} disabled={!view.state.models.length} /></div>
            <fieldset className="crew-field"><legend className="mb-1.5">{t("onboarding.botColor")}</legend>
              <div className="crew-colors">{crewColors.map((color) => <label key={color} aria-label={t(`color.${color}`)}>
                <input type="radio" name="onboarding-color" value={color} checked={bot.color === color} onChange={() => setBot({ ...bot, color })} />
                <BotAvatar bot={{ name: bot.name || "?", color }} size={24} />
              </label>)}</div>
            </fieldset>
          </div>}
        </>}
        {step === "import" && <>
          <h2 id="crew-onboarding-title">{t("onboarding.importTitle")}</h2>
          <p>{t("onboarding.importLine")}</p>
          <div className="crew-onboarding-import">
            <AiAppsImport mode="onboarding" onDone={(result) => { if (result) setImported(true); else setStep("permissions"); }} />
          </div>
        </>}
        {step === "permissions" && <>
          <h2 id="crew-onboarding-title">{t("onboarding.permissionsTitle")}</h2>
          <p>{t("onboarding.permissionsLine")}</p>
          <div className="settings-card crew-onboarding-switches">
            <SwitchRow title={t("onboarding.notify")} description={t("onboarding.notifyLine")} checked={permissions.notifications} onChange={(notifications) => setPermissions({ ...permissions, notifications })} />
            <SwitchRow title={t("system.keepAwake")} description={t("onboarding.keepAwakeLine")} checked={permissions.keepAwake} onChange={(keepAwake) => setPermissions({ ...permissions, keepAwake })} />
            {loginSupported && <SwitchRow title={t("system.openAtLogin")} description={t("system.openAtLoginHint")} checked={permissions.openAtLogin} onChange={(openAtLogin) => setPermissions({ ...permissions, openAtLogin })} />}
          </div>
        </>}
        {problem && <p role="alert" className="connector-problem">{problem}</p>}
      </div>
      <footer>
        {index > 0 && !created && <button type="button" className="button" onClick={() => setStep(steps[index - 1]!)}>{t("common.back")}</button>}
        {/* The import step has its own Skip and "Bring them in"; Continue follows once something came in. */}
        {(step !== "import" || imported) && <button type="submit" className="button primary" disabled={busy || (step === "bot" && !defaultModel)}>
          {step === "permissions" ? t("onboarding.finish") : step === "bot" ? (mode === "crew" ? t("onboarding.createCrew") : t("onboarding.createBot")) : t("common.continue")}
        </button>}
      </footer>
    </form>
  </dialog>;
}
