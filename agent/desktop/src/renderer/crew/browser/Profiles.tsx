import { useEffect, useRef, useState } from "react";
import { ChevronDown, Pencil, Trash2 } from "lucide-react";
import { MAX_PROFILE_NAME, type BrowserOverview, type ImportSource, type PanelTarget, type ProfileChoice, type SignedInSites } from "../../../main/crew/browser/api.js";
import type { CrewBot } from "../../../shared.js";
import { useT } from "../locales/use-locale.js";
import { useAnchored } from "./Menu.js";
import { browserApi } from "./state.js";

/** A sample site in the import field; a domain reads the same in every language. */
const EXAMPLE_SITE = "example.com";

/** A modal `<dialog>` that opens when it mounts. */
function useModal() {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { if (ref.current && !ref.current.open) ref.current.showModal(); }, []);
  return ref;
}

export function ConfirmDialog({ title, line, confirm, danger, close, run }: { title: string; line: string; confirm: string; danger?: boolean; close: () => void; run: () => Promise<void> }) {
  const t = useT();
  const ref = useModal();
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  return <dialog ref={ref} className="bb-dialog" aria-label={title} onClose={close}>
    <h2>{title}</h2>
    <p className="bb-dialog-line">{line}</p>
    {problem && <p role="alert" className="bb-problem">{problem}</p>}
    <div className="bb-dialog-actions">
      <button type="button" className="button" autoFocus onClick={() => ref.current?.close()}>{t("common.cancel")}</button>
      <button type="button" className="button primary" data-danger={danger || undefined} disabled={busy}
        onClick={() => { setBusy(true); void run().then(() => ref.current?.close(), (error: Error) => { setProblem(error.message); setBusy(false); }); }}>{confirm}</button>
    </div>
  </dialog>;
}

/** Copies one site's sign-in from a browser on this computer into the bot's browser. */
export function ImportDialog({ botId, botName, close }: { botId: string; botName: string; close: () => void }) {
  const t = useT();
  const ref = useModal();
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
  return <dialog ref={ref} className="bb-dialog" aria-label={t("browser.import.title")} onClose={close}>
    <form onSubmit={(event) => { event.preventDefault(); void submit(); }}>
      <h2>{t("browser.import.title")}</h2>
      {sources === null ? <p className="bb-dialog-line">{t("browser.import.looking")}</p>
        : !sources.length ? <p className="bb-dialog-line">{t("browser.import.none")} <button type="button" className="screen-link" onClick={() => void pickFolder()}>{t("browser.import.chooseFolder")}</button></p>
        : <div className="bb-form">
          <label><span>{t("browser.import.from")}</span><select className="bb-input" value={source} onChange={(event) => setSource(event.target.value)}>
            {sources.map((entry) => <option key={entry.id} value={entry.id}>{entry.browser} · {entry.profile}</option>)}
          </select></label>
          <button type="button" className="screen-link bb-form-link" onClick={() => void pickFolder()}>{t("browser.import.chooseFolder")}</button>
          <label><span>{t("browser.import.site")}</span><input className="bb-input" placeholder={EXAMPLE_SITE} value={site} autoFocus onChange={(event) => { setSite(event.target.value); setResult(null); }} /></label>
          <p className="bb-note">{site.trim() && chosen ? t("browser.import.copies", { site: site.trim(), browser: chosen.browser, name: botName }) : t("browser.import.only")}</p>
        </div>}
      {result && <p role={result.ok ? "status" : "alert"} className={result.ok ? "bb-note" : "bb-problem"}>{result.text}</p>}
      <div className="bb-dialog-actions">
        <button type="button" className="button" onClick={() => ref.current?.close()}>{result?.ok ? t("browser.import.done") : sources?.length === 0 ? t("browser.close") : t("common.cancel")}</button>
        {!result?.ok && sources?.length !== 0 && <button type="submit" className="button primary" disabled={busy || !source || !site.trim()}>{busy ? t("browser.import.importing") : t("browser.import.import")}</button>}
      </div>
    </form>
  </dialog>;
}

/** The browser a bot uses: its own, a shared profile, a temporary one, or the user's Chrome. */
export function ProfileChooser({ bot, target, overview, locked, report, changed }: { bot: CrewBot; target: PanelTarget; overview: BrowserOverview; locked: string | null; report: (problem: string) => void; changed: () => void }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const placed = useAnchored(button, open, "left");
  useEffect(() => {
    if (!open) return;
    box.current?.querySelector<HTMLInputElement>("input:checked")?.focus();
    const outside = (event: PointerEvent) => { if (!box.current?.contains(event.target as Node) && !button.current?.contains(event.target as Node)) setOpen(false); };
    const escape = (event: KeyboardEvent) => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setOpen(false); button.current?.focus(); } };
    document.addEventListener("pointerdown", outside, true);
    document.addEventListener("keydown", escape, true);
    return () => { document.removeEventListener("pointerdown", outside, true); document.removeEventListener("keydown", escape, true); };
  }, [open]);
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
    setOpen(false);
    button.current?.focus();
    try { await browserApi.setBot(bot.id, { profile }); changed(); } catch (error) { report((error as Error).message); }
  }
  return <div className="bb-profile">
    <button ref={button} type="button" className="bb-profile-button" aria-haspopup="dialog" aria-expanded={open} aria-label={t("browser.profile.button", { title: target.title })}
      onClick={() => setOpen(!open)}><span className="truncate">{target.title}</span><ChevronDown size={13} aria-hidden /></button>
    {open && <div ref={box} className="bb-menu bb-profile-menu" style={placed} role="dialog" aria-label={t("browser.profile.menu")}>
      {locked ? <p className="bb-note px-2 py-1">{locked}</p> : <div role="radiogroup" aria-label={t("browser.profile.where", { name: bot.name })}>
        {choices.map((choice) => <label key={choice.id} className="screen-place" data-checked={target.profile === choice.id || undefined}>
          <input type="radio" name={`bb-profile-${bot.id}`} checked={target.profile === choice.id} onChange={() => void choose(choice.id)} />
          <span className="min-w-0 flex-1"><span className="block text-[13px] font-medium">{choice.title}</span><span className="block text-[11px] leading-4 text-muted">{choice.line}</span></span>
        </label>)}
      </div>}
    </div>}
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
    {sites.sites.length > 0 && <div className="screen-actions"><button type="button" className="button" onClick={() => setConfirmAll(true)}>{t("browser.sites.signOutAll")}</button></div>}
    {confirmAll && <ConfirmDialog title={t("browser.sites.signOutAllTitle")} line={t("browser.sites.signOutAllLine")} confirm={t("browser.sites.signOutAll")} danger close={() => setConfirmAll(false)} run={async () => setSites(await browserApi.signOut(botId, null))} />}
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
            <span className="block truncate text-[11px] text-muted">{overview.usedBy[profile.id]?.length ? t("browser.profiles.usedBy", { names: overview.usedBy[profile.id]!.join(", ") }) : t("browser.profiles.notInUse")}</span></span>
          <button type="button" className="icon-button" aria-label={t("browser.profiles.rename", { name: profile.name })} onClick={() => { setRenaming(profile.id); setDraft(profile.name); }}><Pencil size={13} /></button>
          <button type="button" className="icon-button" aria-label={t("browser.profiles.delete", { name: profile.name })} onClick={() => setDeleting(profile.id)}><Trash2 size={13} /></button>
        </>}
      </li>)}
    </ul>}
    <form className="bb-new-profile" onSubmit={(event) => { event.preventDefault(); void run(browserApi.createProfile(name)).then(() => setName("")); }}>
      <input className="bb-input min-w-0 flex-1" aria-label={t("browser.profiles.newName")} placeholder={t("browser.profiles.newName")} maxLength={MAX_PROFILE_NAME} value={name} onChange={(event) => setName(event.target.value)} />
      <button type="submit" className="button" disabled={!name.trim()}>{t("browser.profiles.create")}</button>
    </form>
    {target && <ConfirmDialog title={t("browser.profiles.deleteTitle", { name: target.name })} danger confirm={t("browser.profiles.deleteConfirm")} close={() => setDeleting(null)}
      line={overview.usedBy[target.id]?.length ? t("browser.profiles.deleteLineUsed", { names: overview.usedBy[target.id]!.join(", ") }) : t("browser.profiles.deleteLine")}
      run={() => browserApi.deleteProfile(target.id)} />}
  </div>;
}
