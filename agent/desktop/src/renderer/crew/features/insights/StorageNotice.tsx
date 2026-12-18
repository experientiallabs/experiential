import { useEffect, useState } from "react";
import { X } from "lucide-react";
import type { InsightsApi, StorageStatus } from "../../../../main/crew-features/insights/index.js";
import { Button, IconButton } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { crewFeature } from "../../view.js";
import { problemOf } from "../shell/api.js";
import { formatBytes } from "./format.js";

export const insights = crewFeature<InsightsApi>("insights");
const RECHECK_MS = 10 * 60_000;

/** A strip under the chat header while the disk under Crew's data runs low (in flow, so it pushes the chat down); checked every 10 minutes. */
export function StorageNotice() {
  const t = useT();
  const [status, setStatus] = useState<StorageStatus | null>(null);
  const [dismissed, setDismissed] = useState(false);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    let current = true;
    const check = () => void insights.storage().then((next) => { if (current) setStatus(next); }, () => {});
    check();
    const timer = window.setInterval(check, RECHECK_MS);
    return () => { current = false; window.clearInterval(timer); };
  }, []);
  if (!status?.low || dismissed) return null;
  return <div className="insights-storage" role="status" aria-label={t("insights.storage.title")}>
    <span className="insights-storage-mark" aria-hidden />
    <p><strong>{t("insights.storage.title")}</strong> {t("insights.storage.line", { free: formatBytes(status.freeBytes), data: formatBytes(status.dataBytes) })}
      {problem && <span className="insights-danger"> {problem}</span>}</p>
    <Button size="sm" className="insights-storage-action" onClick={() => void insights.openDataFolder().then(() => setProblem(""), (error) => setProblem(problemOf(error)))}>{t("insights.storage.open")}</Button>
    <IconButton size={24} label={t("insights.storage.dismiss")} icon={<X size={14} />} onClick={() => setDismissed(true)} />
  </div>;
}
