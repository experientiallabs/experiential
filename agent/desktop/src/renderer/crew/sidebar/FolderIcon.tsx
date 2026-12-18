import { BookOpen, Briefcase, FlaskConical, Folder, House, Inbox, Lightbulb, Palette, Rocket, Sprout, Star, Wrench, type LucideIcon } from "lucide-react";
import { folderIconName, type FolderIconName } from "./folders.js";

const GLYPHS: Record<FolderIconName, LucideIcon> = {
  folder: Folder, briefcase: Briefcase, home: House, inbox: Inbox, lightbulb: Lightbulb, rocket: Rocket,
  palette: Palette, flask: FlaskConical, book: BookOpen, sprout: Sprout, star: Star, wrench: Wrench,
};

/** A folder's icon: a 14px muted lucide glyph, never an emoji. */
export function FolderIcon({ icon, size = 14 }: { icon: string | undefined; size?: number }) {
  const Glyph = GLYPHS[folderIconName(icon)];
  return <Glyph size={size} aria-hidden="true" className="crew-sb-folder-icon" />;
}
