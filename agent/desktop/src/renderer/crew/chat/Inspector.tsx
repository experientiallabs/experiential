import type { RunEvent, Turn } from "../../../shared.js";
import { Button, Credits, Dialog } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";

/** An event as shown: pretty JSON without the dollar cost (it shows as credits on the event's line). */
export function eventBody(event: RunEvent): { json: string; costUsd: number | null } {
  const { costUsd, ...rest } = event as RunEvent & { costUsd?: number };
  return { json: JSON.stringify(rest, null, 2), costUsd: typeof costUsd === "number" ? costUsd : null };
}

/** The conversation's raw run events, one run per section and one block per event, for when something looks wrong. */
export function Inspector({ turns, close }: { turns: Turn[]; close(): void }) {
  const t = useT();
  const text = turns.map((turn) => `# run ${turn.id}\n${turn.events.map((event) => JSON.stringify(event)).join("\n")}`).join("\n\n");
  const events = turns.reduce((sum, turn) => sum + turn.events.length, 0);
  return <Dialog title={t("chatui.inspector.title")} width="wide" onClose={close} className="crew-inspector"
    footer={<>
      <span className="crew-inspector-count">{t("chatui.inspector.counts", { runs: turns.length, events })}</span>
      <Button size="sm" onClick={() => void window.desktop.copyText(text)}>{t("chatui.inspector.copyAll")}</Button>
    </>}>
    {!events ? <p className="text-muted">{t("chatui.inspector.empty")}</p>
      : turns.map((turn) => <section key={turn.id} className="crew-inspector-run">
        {turn.events.map((event, index) => {
          const { json, costUsd } = eventBody(event);
          return <div key={index} className="crew-inspector-event">
            <p className="crew-inspector-meta"><span>{index + 1}</span><span>{event.type}</span>{costUsd !== null && costUsd > 0 && <Credits usd={costUsd} />}</p>
            <pre>{json}</pre>
          </div>;
        })}
      </section>)}
  </Dialog>;
}
