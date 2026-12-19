import { useEffect, useState } from "react";
import { ChevronDown, Pencil, Trash2 } from "lucide-react";
import { MAX_PROFILE_NAME, type BrowserOverview, type ImportSource, type PanelTarget, type ProfileChoice, type SignedInSites } from "../../../main/crew/browser/api.js";
import type { CrewBot } from "../../../shared.js";
import { useT } from "../locales/use-locale.js";
import { Button, ConfirmDialog, Dialog, IconButton, Menu, Select, useMenu, type MenuEntry } from "../../ui/index.js";
import { browserApi } from "./state.js";

/** A sample site in the import field; a domain reads the same in every language. */
const EXAMPLE_SITE = "example.com";

/** Copies one site's sign-in from a browser on this computer into the bot's browser. */
export function ImportDialog({ botId, botName, close }: { botId: string; botName: string; close: () => void }) {
  const t = useT();
  const [sources, setSources] = useState<ImportSource[] | null>(null);
  const [source, setSource] = useState("");
  const [site, setSite] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null);
  useEffect(() => { void browserApi.importSources().then((list) => { setSources(list); setSource(list[0]?.id ?? ""); }, () => setSources([])); }, []);
  /** A Firefox profile or Safari's cookie folder the browsers list does not show. */
  async function pickFolder() {
    setResult(null);
    try {
      const picked = await browserApi.pickImportFolder();
      if (!picked) return;
      setSources((list) => [...(list ?? []).filter((entry) => entry.id !== picked.id), picked]);
      setSource(picked.id);
    } catch (error) { setResult({ ok: false, text: (error as Error).message }); }
  }
  const chosen = sources?.find((entry) => entry.id === source);
  async function submit() {
    setBusy(true); setResult(null);
    try {
      const outcome = await browserApi.importSignIn(botId, source, site);
      setResult(outcome.ok ? { ok: true, text: t("browser.import.imported", { count: outcome.count, site: outcome.site }) } : { ok: false, text: outcome.message });
    } catch (error) { setResult({ ok: false, text: (error as Error).message }); }
    setBusy(false);
  }
  const none = sources?.length === 0;
  return <Dialog title={t("browser.import.title")} onClose={close} onSubmit={() => void submit()} dirty={!!site.trim() && !result?.ok}
    footer={none ? <><Button onClick={close}>{t("common.cancel")}</Button><Button variant="primary" onClick={() => void pickFolder()}>{t("browser.import.chooseFolder")}</Button></>
      : <><Button onClick={close}>{result?.ok ? t("browser.import.done") : t("common.cancel")}</Button>
        {!result?.ok && <Button type="submit" variant="primary" disabled={busy || !source || !site.trim()}>{busy ? t("browser.import.importing") : t("browser.import.import")}</Button>}</>}>
    {sources === null ? <p className="bb-dialog-line">{t("browser.import.looking")}</p>
      : none ? <p className="bb-dialog-line">{t("browser.import.none")}</p>
      : <div className="bb-form">
        <label><span>{t("browser.import.site")}</span><input className="bb-input" placeholder={EXAMPLE_SITE} value={site} onChange={(event) => { setSite(event.target.value); setResult(null); }} /></label>
        <div className="bb-form-row"><span>{t("browser.import.from")}</span>
          <Select label={t("browser.import.from")} value={source || null} onChange={setSource} options={sources.map((entry) => ({ value: entry.id, label: `${entry.browser} · ${entry.profile}` }))} />
          <button type="button" className="screen-link" onClick={() => void pickFolder()}>{t("browser.import.chooseFolder")}</button></div>
        <p className="bb-note">{site.trim() && chosen ? t("browser.import.copies", { site: site.trim(), browser: chosen.browser, name: botName }) : t("browser.import.only")}</p>
      </div>}
    {result && <p role={result.ok ? "status" : "alert"} className={result.ok ? "bb-note mt-2" : "bb-problem mt-2"}>{result.text}</p>}
  </Dialog>;
}

/** The browser a bot uses: its own, a shared profile, a temporary one, or the user's Chrome. */
export function ProfileChooser({ bot, target, overview, locked, report, changed }: { bot: CrewBot; target: PanelTarget; overview: BrowserOverview; locked: string | null; report: (problem: string) => void; changed: () => void }) {
  const t = useT();
  const menu = useMenu();
  const [managing, setManaging] = useState(false);
  const choices: { id: ProfileChoice; title: string; line: string }[] = [
    { id: "own", title: t("browser.profile.own", { name: bot.name }), line: t("browser.profile.ownLine") },
    ...overview.profiles.map((profile) => {
      const others = (overview.usedBy[profile.id] ?? []).filter((name) => name !== bot.name);
      return { id: profile.id, title: profile.name, line: others.length ? t("browser.profile.sharedWith", { names: others.join(", ") }) : t("browser.profile.shared") };
    }),
    { id: "temporary", title: t("browser.profile.temporary"), line: t("browser.profile.temporaryLine") },
    { id: "chrome", title: t("browser.chrome.label"), line: t("browser.profile.chromeLine") },
  ];
  async function choose(profile: ProfileChoice) {
    try { await browserApi.setBot(bot.id, { profile }); changed(); } catch (error) { report((error as Error).message); }
  }
  const entries: MenuEntry[] = [
    ...(locked ? [{ kind: "heading" as const, id: "locked", label: locked }] : []),
    ...choices.map((choice): MenuEntry => ({ id: choice.id, label: choice.title, hint: choice.line, checked: target.profile === choice.id, disabled: !!locked, run: () => void choose(choice.id) })),
    { kind: "separator", id: "s" },
    { id: "manage", label: `${t("browser.tab.manageProfiles")}...`, run: () => setManaging(true) },
  ];
  return <div className="bb-profile">
    <button type="button" className="ui-select" aria-haspopup="menu" aria-expanded={menu.anchor !== null} aria-label={t("browser.profile.button", { title: target.title })}
      onClick={(event) => menu.toggle(event.currentTarget)}><span className="ui-select-value">{target.title}</span><ChevronDown size={14} aria-hidden className="ui-select-chevron" /></button>
    {menu.anchor && <Menu label={t("browser.profile.where", { name: bot.name })} anchor={menu.anchor} close={menu.close} entries={entries} />}
    {managing && <Dialog title={t("browser.tab.manageProfiles")} onClose={() => setManaging(false)} footer={<Button onClick={() => setManaging(false)}>{t("browser.close")}</Button>}>
      <ManageProfiles overview={overview} report={report} />
    </Dialog>}
  </div>;
}

/** The sites a browser is signed in to, with Sign out per site; other sites' cookies listed apart. */
export function SignedInSitesList({ botId, refresh }: { botId: string; refresh?: string }) {
  const t = useT();
  const [sites, setSites] = useState<SignedInSites | null>(null);
  const [problem, setProblem] = useState("");
  const [confirmAll, setConfirmAll] = useState(false);
  const load = () => { setProblem(""); void browserApi.sites(botId).then(setSites, (error: Error) => setProblem(error.message)); };
  useEffect(() => {
    // Pages load their cookies a moment after they open.
    const timer = setTimeout(load, refresh ? 800 : 0);
    return () => clearTimeout(timer);
  }, [botId, refresh]);
  const signOut = (site: string | null) => void browserApi.signOut(botId, site).then(setSites, (error: Error) => setProblem(error.message));
  if (problem) return <p className="bb-problem" role="alert">{problem} <button type="button" className="screen-link" onClick={load}>{t("browser.retry")}</button></p>;
  if (!sites) return <p className="bb-note">{t("browser.sites.checking")}</p>;
  const first = sites.sites.filter((entry) => entry.firstParty);
  const others = sites.sites.filter((entry) => !entry.firstParty);
  return <div className="bb-sites">
    {sites.sharedWith.length > 0 && <p className="bb-note">{t("browser.sites.shareWarning", { names: sites.sharedWith.join(", ") })}</p>}
    {!first.length ? <p className="bb-note">{t("browser.sites.none")}</p> : <ul aria-label={t("browser.tab.signedIn")}>
      {first.map((entry) => <li key={entry.site}><span className="min-w-0 flex-1 truncate">{entry.site}</span>
        <button type="button" className="bb-row-action" aria-label={t("browser.sites.signOutOf", { site: entry.site })} onClick={() => signOut(entry.site)}>{t("browser.sites.signOut")}</button></li>)}
    </ul>}
    {others.length > 0 && <details className="bb-details">
      <summary>{t("browser.sites.others", { count: others.length })}</summary>
      <ul aria-label={t("browser.sites.othersLabel")}>{others.map((entry) => <li key={entry.site}><span className="min-w-0 flex-1 truncate">{entry.site}</span>
        <button type="button" className="bb-row-action" aria-label={t("browser.sites.clearSite", { site: entry.site })} onClick={() => signOut(entry.site)}>{t("browser.sites.clear")}</button></li>)}</ul>
    </details>}
    {sites.sites.length > 0 && <div className="screen-actions"><Button size="sm" onClick={() => setConfirmAll(true)}>{t("browser.sites.signOutAll")}</Button></div>}
    {confirmAll && <ConfirmDialog request={{ title: t("browser.sites.signOutAllTitle"), body: t("browser.sites.signOutAllLine"), action: t("browser.sites.signOutAll"), danger: true }}
      answer={(yes) => { setConfirmAll(false); if (yes) signOut(null); }} />}
  </div>;
}

/** Shared profiles: create, rename (click the name), delete. Used in the Browser tab and in Settings. */
export function ManageProfiles({ overview, report }: { overview: BrowserOverview; report: (problem: string) => void }) {
  const t = useT();
  const [name, setName] = useState("");
  const [renaming, setRenaming] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [deleting, setDeleting] = useState<string | null>(null);
  const run = (work: Promise<unknown>) => work.catch((error: Error) => report(error.message));
  const target = overview.profiles.find((profile) => profile.id === deleting);
  return <div className="bb-profiles">
    {!overview.profiles.length ? <p className="bb-note">{t("browser.profiles.none")}</p> : <ul aria-label={t("browser.settings.sharedProfiles")}>
      {overview.profiles.map((profile) => <li key={profile.id}>
        {renaming === profile.id ? <form className="flex min-w-0 flex-1 gap-2" onSubmit={(event) => { event.preventDefault(); void run(browserApi.renameProfile(profile.id, draft)).then(() => setRenaming(null)); }}>
          <input className="bb-input min-w-0 flex-1" aria-label={t("browser.profiles.name")} maxLength={MAX_PROFILE_NAME} autoFocus value={draft} onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => { if (event.key === "Escape") { event.preventDefault(); setRenaming(null); } }} />
          <button type="submit" className="button">{t("common.save")}</button>
        </form> : <>
          <span className="min-w-0 flex-1"><span className="block truncate text-[13px]">{profile.name}</span>
            <span className="block truncate text-meta text-muted">{overview.usedBy[profile.id]?.length ? t("browser.profiles.usedBy", { names: overview.usedBy[profile.id]!.join(", ") }) : t("browser.profiles.notInUse")}</span></span>
          <span className="bb-row-tools">
            <IconButton size={24} label={t("browser.profiles.rename", { name: profile.name })} icon={<Pencil size={13} />} onClick={() => { setRenaming(profile.id); setDraft(profile.name); }} />
            <IconButton size={24} label={t("browser.profiles.delete", { name: profile.name })} icon={<Trash2 size={13} />} onClick={() => setDeleting(profile.id)} />
          </span>
        </>}
      </li>)}
    </ul>}
    <form className="bb-new-profile" onSubmit={(event) => { event.preventDefault(); void run(browserApi.createProfile(name)).then(() => setName("")); }}>
      <input className="bb-input min-w-0 flex-1" aria-label={t("browser.profiles.newName")} placeholder={t("browser.profiles.newName")} maxLength={MAX_PROFILE_NAME} value={name} onChange={(event) => setName(event.target.value)} />
      <button type="submit" className="button" disabled={!name.trim()}>{t("browser.profiles.create")}</button>
    </form>
    {target && <ConfirmDialog request={{ title: t("browser.profiles.deleteTitle", { name: target.name }), action: t("browser.profiles.deleteConfirm"), danger: true,
      body: overview.usedBy[target.id]?.length ? t("browser.profiles.deleteLineUsed", { names: overview.usedBy[target.id]!.join(", ") }) : t("browser.profiles.deleteLine") }}
      answer={(yes) => { setDeleting(null); if (yes) void run(browserApi.deleteProfile(target.id)); }} />}
  </div>;
}
