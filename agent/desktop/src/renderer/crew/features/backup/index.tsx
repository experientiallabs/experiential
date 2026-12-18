import { settingsSections } from "../../slots/settings.js";
import { t } from "../../locales/use-locale.js";
import { BackupSettings } from "./BackupSettings.js";
import { StorageSettings } from "./StorageSettings.js";

settingsSections.register({ id: "backup", order: 60, get label() { return t("sharing.backup.section"); }, render: (view) => <BackupSettings view={view} /> });
settingsSections.register({ id: "storage", order: 61, get label() { return t("sharing.storage.section"); }, render: () => <StorageSettings /> });
