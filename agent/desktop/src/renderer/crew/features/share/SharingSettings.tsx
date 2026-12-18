import { useEffect, useState } from "react";
import { Copy } from "lucide-react";
import type { ControlInfo, ShareApi } from "../../../../main/crew-features/share.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { messageOf } from "./ShareDialog.js";
import { openShare } from "./store.js";

const api = crewFeature<ShareApi>("share");

function CopyBlock({ label, text }: { label: string; text: string }) {
  const [copied, setCopied] = useState(false);
  return <div className="share-code">
    <pre aria-label={label}>{text}</pre>
    <button className="icon-button" aria-label={`Copy ${label.toLowerCase()}`} title={copied ? "Copied" : "Copy"}
      onClick={() => void window.desktop.copyText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); })}><Copy size={14} /></button>
  </div>;
}

/** Settings → Sharing: import, templates, export everything, and how scripts and MCP clients reach Crew. */
export function SharingSettings({ view }: { view: CrewView }) {
  const [info, setInfo] = useState<ControlInfo | null>(null);
  useEffect(() => { void api.control().then(setInfo, (error) => view.report(messageOf(error))); }, []);
  // The sharing dialog opens over Settings; closing it returns here.
  const go = openShare;
  return <div className="flex flex-col gap-6">
    <section className="flex flex-col gap-3" aria-label="Teams">
      <h3 className="text-[13px] font-semibold">Teams</h3>
      <div className="flex flex-wrap gap-2">
        <button className="button" onClick={() => go({ kind: "import" })}>Import…</button>
        <button className="button" onClick={() => go({ kind: "gallery" })}>Templates</button>
        <button className="button" disabled={!view.roster.bots.length} onClick={() => go({ kind: "export", target: { kind: "team" } })}>Export everything…</button>
      </div>
    </section>
    <section className="flex flex-col gap-3" aria-label="Scripts and other apps">
      <h3 className="text-[13px] font-semibold">Scripts and other apps</h3>
      <p className="text-xs leading-5 text-muted">{info?.running ? "While Crew is open, the exp-code command line and MCP clients on this computer can list bots, send messages and wait for replies." : "Not available: Crew could not open its local control socket."}</p>
      {info && <>
        <span className="text-xs font-medium">Command line</span>
        <CopyBlock label="Command" text={info.cli} />
        <span className="text-xs font-medium">MCP client configuration</span>
        <CopyBlock label="MCP configuration" text={info.mcpConfig} />
      </>}
    </section>
  </div>;
}
