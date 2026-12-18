import { useState, type ReactNode } from "react";
import { Check, Copy, Ellipsis, Eye, Heart, Laugh, PartyPopper, Reply, SmilePlus, ThumbsDown, ThumbsUp } from "lucide-react";
import { Menu, useMenu, type MenuEntry } from "./Menu.js";

/** The reactions a message can carry, stored by name and drawn as icons. */
export const REACTION_ICONS: Record<string, { icon: typeof ThumbsUp; label: string }> = {
  yes: { icon: ThumbsUp, label: "Yes, go ahead" },
  no: { icon: ThumbsDown, label: "No" },
  love: { icon: Heart, label: "Love it" },
  funny: { icon: Laugh, label: "Funny" },
  celebrate: { icon: PartyPopper, label: "Celebrate" },
  looking: { icon: Eye, label: "Looking into it" },
};

function IconButton({ label, onClick, children, expanded, done }: { label: string; onClick(event: React.MouseEvent<HTMLButtonElement>): void; children: ReactNode; expanded?: boolean; done?: boolean }) {
  return <button type="button" aria-label={label} title={label} aria-expanded={expanded} data-done={done || undefined} onClick={onClick}>{children}</button>;
}

/**
 * The bar that appears beside a message on hover or focus: reply, copy, react and "more". The same
 * "more" menu opens on right click (the caller passes `menu` there too).
 */
export function MessageActions({ copy, reply, react, menu, hidden }: {
  copy(): Promise<void>;
  reply?: () => void;
  react?: (reaction: string) => void;
  menu: MenuEntry[];
  hidden?: boolean;
}) {
  const [copied, setCopied] = useState<"done" | "failed" | null>(null);
  const more = useMenu();
  const reactions = useMenu();
  if (hidden) return null;
  return <div className="crew-actions" data-open={more.anchor || reactions.anchor ? "" : undefined} role="toolbar" aria-label="Message actions">
    {reply && <IconButton label="Reply" onClick={reply}><Reply size={15} /></IconButton>}
    <IconButton label={copied === "done" ? "Copied" : copied === "failed" ? "Copy failed" : "Copy message"} done={copied === "done"} onClick={() => {
      void copy().then(() => setCopied("done"), () => setCopied("failed")).finally(() => setTimeout(() => setCopied(null), 1600));
    }}>{copied === "done" ? <Check size={15} /> : <Copy size={15} />}</IconButton>
    {react && <IconButton label="React" expanded={!!reactions.anchor} onClick={(event) => reactions.toggle(event.currentTarget)}><SmilePlus size={15} /></IconButton>}
    <IconButton label="More actions" expanded={!!more.anchor} onClick={(event) => more.toggle(event.currentTarget)}><Ellipsis size={15} /></IconButton>
    {more.anchor && <Menu label="Message actions" anchor={more.anchor} close={more.close} entries={menu} />}
    {reactions.anchor && react && <Menu label="React" anchor={reactions.anchor} close={reactions.close}
      entries={Object.entries(REACTION_ICONS).map(([id, { icon: Icon, label }]) => ({ id, label, icon: <Icon size={15} />, run: () => react(id) }))} />}
  </div>;
}

/** Reaction chips under a message; clicking one takes the reaction back. */
export function Reactions({ reactions, toggle }: { reactions: string[]; toggle(reaction: string): void }) {
  if (!reactions.length) return null;
  return <div className="crew-reactions">
    {reactions.map((reaction) => {
      const entry = REACTION_ICONS[reaction];
      if (!entry) return null;
      const Icon = entry.icon;
      return <button key={reaction} type="button" aria-label={`${entry.label}: you. Remove`} title={`${entry.label}: you`} onClick={() => toggle(reaction)}><Icon size={13} /></button>;
    })}
  </div>;
}
