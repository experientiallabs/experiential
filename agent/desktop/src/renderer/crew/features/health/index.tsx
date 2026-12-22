// Crew's health feature: the health scan (Help), and decisions, performance and caches (Diagnostics). Host module: main/crew-features/health.ts.
import { t } from "../../locales/use-locale.js";
import { settingsSections } from "../../slots/settings.js";
import { DiagnosticsMore } from "./diagnostics-more.js";

settingsSections.register({ id: "health-diagnostics", order: 91, advanced: true, get label() { return t("health.diagnostics"); },
  rows: () => [t("health.decisions"), t("health.performance"), t("health.startedIn"), t("health.caches")],
  render: (view) => <DiagnosticsMore view={view} /> });
