import type { DesktopVariant } from "../shared.js";

/** Selects the renderer: the classic chat app by default, Crew with `EXP_CODE_DESKTOP_VARIANT=crew`. */
export const VARIANT_ENV = "EXP_CODE_DESKTOP_VARIANT";

export function desktopVariant(env: NodeJS.ProcessEnv): DesktopVariant {
  const value = env[VARIANT_ENV]?.trim().toLowerCase() ?? "";
  if (value === "" || value === "classic") return "classic";
  if (value === "crew") return "crew";
  throw new Error(`${VARIANT_ENV} must be "classic" or "crew".`);
}

/** Crew keeps its own profile unless one is chosen, so it runs beside the classic app. */
export function variantProfileName(variant: DesktopVariant): string | null {
  return variant === "crew" ? "EXP Code Crew" : null;
}
