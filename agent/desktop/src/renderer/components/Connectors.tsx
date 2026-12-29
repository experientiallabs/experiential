import { useEffect, useState } from "react";
import type { ToolApproval, ConnectorStatus } from "../../shared.js";
import githubMark from "../assets/github.svg";
import slackMark from "../assets/slack.svg";
import { connectorLogos } from "../assets/connectors/index.js";

const marks: Record<string, string> = { ...connectorLogos, github: githubMark, slack: slackMark };

/** Whether a connector ships its own logo; rows without one show no tile at all. */
export function hasConnectorMark(id: string): boolean { return id in marks; }

/** A connector's bundled logo. Custom connectors, which have none, get a neutral monogram tile. */
export function ConnectorMark({ id, name, className = "" }: { id: string; name: string; className?: string }) {
  const icon = marks[id];
  if (icon) return <span className={"connector-mark " + className}><img className={id} src={icon} alt="" /></span>;
  const letters = name.replace(/[^\p{L}\p{N} ]/gu, "").split(" ").filter(Boolean).slice(0, 2).map(word => word[0]!.toUpperCase()).join("") || "?";
  return <span className={"connector-mark monogram " + className} aria-hidden="true">{letters}</span>;
}

export function useConnectors() {
  const [rows, setRows] = useState<ConnectorStatus[]>([]);
  const [problem, setProblem] = useState("");
  const [reviews, setReviews] = useState<ToolApproval[]>([]);
  useEffect(() => {
    let statusVersion = 0, reviewVersion = 0;
    function readStatus() {
      const v = ++statusVersion;
      void window.desktop.connectors().then(result => { if (v === statusVersion) { setRows(result); setProblem(""); } },
        (error: Error) => { if (v === statusVersion) { setRows([]); setProblem(error.message); } });
    }
    function readReview() {
      const v = ++reviewVersion;
      void window.desktop.toolReviews().then(result => { if (v === reviewVersion) setReviews(result); },
        (error: Error) => { if (v === reviewVersion) setProblem(error.message); });
    }
    const stop = window.desktop.onEvent(event => {
      if (event.type === "connectors-changed") readStatus();
      if (event.type === "tool-review") readReview();
    });
    readStatus(); readReview();
    return () => { statusVersion++; reviewVersion++; stop(); };
  }, []);
  // Each conversation answers its own requests in order, so its first waiting request is the one to show.
  const reviewFor = (conversationId: string | null | undefined) => reviews.find(entry => entry.conversationId === conversationId) ?? null;
  return { rows, problem, reviews, review: reviews[0] ?? null, reviewFor };
}

/** The one argument a person needs to judge a local request: the command, file, address or query. */
export function requestTarget(args: Record<string, unknown> | undefined): string | null {
  for (const key of ["command", "path", "file_path", "url", "query", "pattern", "target"]) {
    const value = args?.[key];
    if (typeof value === "string" && value.trim()) return value.trim();
  }
  return null;
}

