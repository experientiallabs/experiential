import { useEffect, useRef, useState } from "react";

/**
 * A page a bot or a connector built, in a sandboxed frame of its own origin: scripts run, but the
 * page has no access to the app, its storage or the network, and cannot open windows or navigate
 * the app. A bridge answers the page's JSON-RPC messages (MCP Apps): it can size itself, put a
 * message in the chat's box, open an https link in the browser and, for a connector app, call that
 * server's read-only tools.
 */
export interface FrameBridge {
  /** The tool call the app belongs to: its arguments and its result, sent once the app is ready. */
  tool?: { args: Record<string, unknown>; output: string; isError: boolean };
  /** Puts text in the chat's message box for the user to send. */
  message?(text: string): void;
  openLink?(url: string): Promise<void>;
  callTool?(name: string, args: unknown): Promise<string>;
}

type Rpc = { jsonrpc?: string; id?: string | number; method?: string; params?: Record<string, unknown> };
const PROTOCOL_VERSION = "2025-11-21";

/** Text of an MCP content value: one block or a list of blocks. */
export function textOf(content: unknown): string {
  const blocks = Array.isArray(content) ? content : [content];
  return blocks.flatMap((block) => block && typeof block === "object" && "text" in block && typeof block.text === "string" ? [block.text] : []).join("\n");
}

export function AppFrame({ src, title, bridge, height, scripts = true, className, onLoad }: {
  src: string; title: string; bridge?: FrameBridge; height?: number; scripts?: boolean; className?: string; onLoad?: () => void;
}) {
  const frame = useRef<HTMLIFrameElement>(null);
  const [fitted, setFitted] = useState<number | null>(null);
  const current = useRef(bridge);
  current.current = bridge;
  useEffect(() => {
    if (!bridge) return;
    const post = (message: object) => frame.current?.contentWindow?.postMessage({ jsonrpc: "2.0", ...message }, "*");
    const theme = () => matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    async function answer(rpc: Rpc): Promise<unknown> {
      const params = rpc.params ?? {};
      switch (rpc.method) {
        case "ui/initialize": return { protocolVersion: PROTOCOL_VERSION, hostInfo: { name: "Exp Desktop Crew", version: "1" },
          hostCapabilities: { openLinks: {}, ...(current.current?.callTool ? { serverTools: {} } : {}) },
          hostContext: { theme: theme(), displayMode: "inline", availableDisplayModes: ["inline"] } };
        case "ping": return {};
        case "ui/request-display-mode": return { mode: "inline" };
        case "ui/open-link": {
          if (!current.current?.openLink || typeof params.url !== "string") throw new Error("Links cannot open from here.");
          await current.current.openLink(params.url); return {};
        }
        case "ui/message": {
          const text = textOf(params.content).trim();
          if (!current.current?.message || !text) throw new Error("This page cannot write in the chat.");
          current.current.message(text); return {};
        }
        case "tools/call": {
          if (!current.current?.callTool || typeof params.name !== "string") throw new Error("This page cannot call tools.");
          return { content: [{ type: "text", text: await current.current.callTool(params.name, params.arguments) }] };
        }
        default: throw Object.assign(new Error(`${rpc.method ?? "This request"} is not supported here.`), { code: -32601 });
      }
    }
    function receive(event: MessageEvent) {
      if (event.source !== frame.current?.contentWindow || !event.data || typeof event.data !== "object") return;
      const rpc = event.data as Rpc;
      if (typeof rpc.method !== "string") return;
      if (rpc.method === "ui/notifications/size-changed") {
        const next = Number(rpc.params?.height);
        if (Number.isFinite(next)) setFitted(Math.min(720, Math.max(120, Math.ceil(next))));
        return;
      }
      if (rpc.method === "ui/notifications/initialized") {
        const tool = current.current?.tool;
        if (tool) {
          post({ method: "ui/notifications/tool-input", params: { arguments: tool.args } });
          post({ method: "ui/notifications/tool-result", params: { content: [{ type: "text", text: tool.output }], isError: tool.isError } });
        }
        return;
      }
      if (rpc.id === undefined) return;
      const id = rpc.id;
      answer(rpc).then((result) => post({ id, result }),
        (error: Error & { code?: number }) => post({ id, error: { code: error.code ?? -32000, message: error.message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "") } }));
    }
    window.addEventListener("message", receive);
    return () => window.removeEventListener("message", receive);
  }, [bridge !== undefined]);
  return <iframe ref={frame} src={src} title={title} className={className} sandbox={scripts ? "allow-scripts" : ""} referrerPolicy="no-referrer" onLoad={onLoad}
    style={height !== undefined || fitted !== null ? { height: fitted ?? height } : undefined} />;
}
