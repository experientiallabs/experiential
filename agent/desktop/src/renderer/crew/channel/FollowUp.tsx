import { useRef, useState } from "react";
import { ChevronDown } from "lucide-react";
import type { CrewSendMode } from "../../../shared.js";
import { ChatMenu } from "../ChatMenu.js";

const choices: { mode: CrewSendMode; label: string }[] = [
  { mode: "steer", label: "Send now, into this turn" },
  { mode: "queue", label: "Queue after this turn" },
  { mode: "restart", label: "Restart the turn with it" },
];

/**
 * Beside Stop while a chat works: send a follow-up into the running turn (Enter), queue it after the
 * turn, or restart the turn with it. Cmd/Ctrl+Enter queues.
 */
export function FollowUp({ disabled, send }: { disabled: boolean; send(mode: CrewSendMode): void }) {
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const toggle = useRef<HTMLButtonElement>(null);
  return <span className="crew-followup">
    <button type="button" className="button crew-followup-send" disabled={disabled} title="Add it to the current turn (Enter)" onClick={() => send("steer")}>Send now</button>
    <button ref={toggle} type="button" className="icon-button" disabled={disabled} aria-label="Choose how to send this message" aria-haspopup="menu"
      onClick={() => { const box = toggle.current!.getBoundingClientRect(); setMenu({ x: box.right - 200, y: box.top - 12 - choices.length * 32 }); }}><ChevronDown size={14} /></button>
    {menu && <ChatMenu label="Choose how to send this message" at={menu} close={() => setMenu(null)}
      actions={choices.map((choice) => ({ id: choice.mode, label: choice.label, run: () => send(choice.mode) }))} />}
  </span>;
}
