import { t } from "../locales/use-locale.js";
import { botTemplates, type BotTemplate, type TemplateCategory } from "./templates.js";

/**
 * The bundled templates in the window's language. `templates.ts` stays the English source the main
 * process shares; the renderer shows and creates bots from these copies (name, category id, look and
 * reply style unchanged).
 */
export function localTemplate(template: BotTemplate): BotTemplate {
  const key = `shellui.template.${template.name.toLowerCase()}`;
  return { ...template, role: t(`${key}.role`), description: t(`${key}.description`), personality: t(`${key}.personality`) };
}

export function localTemplates(): BotTemplate[] { return botTemplates.map(localTemplate); }

/** A template category's label. */
export function categoryLabel(category: TemplateCategory | "All"): string {
  return t(`shellui.category.${category.toLowerCase()}`);
}
