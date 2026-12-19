import { useState, type ReactNode } from "react";
import { FileText } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { useT } from "../locales/use-locale.js";

const SHOWN = 20;

/**
 * The files the bot wrote. A feature's Files tab (the Files feature: working folder, team files)
 * takes the place of the plain file list as `filesSection`.
 */
export function LibraryTab({ bot, files, openFile, filesSection }: {
  bot: CrewBot; files: { path: string }[]; openFile: (path: string) => void; filesSection?: ReactNode[];
}) {
  const t = useT();
  const [all, setAll] = useState(false);
  if (filesSection?.length) return <div className="crew-bp-stack">{filesSection}</div>;
  const shown = all ? files : files.slice(0, SHOWN);
  return <div className="crew-bp-stack">
    <section aria-label={t("crew.profile.files")}>
      {files.length ? <>
        {shown.map((file) => <button type="button" className="file-item" key={file.path} title={file.path} onClick={() => openFile(file.path)}>
          <FileText size={14} className="shrink-0 text-muted" /><span className="truncate">{file.path}</span></button>)}
        {files.length > SHOWN && <button type="button" className="crew-bp-toggle" aria-expanded={all} onClick={() => setAll((value) => !value)}>
          {all ? t("shellui.overview.showFewer") : t("shellui.library.showAll", { count: files.length })}</button>}
      </> : <p className="crew-bp-empty">{t("shellui.library.empty", { name: bot.name })}</p>}
    </section>
  </div>;
}
