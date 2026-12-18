import { settingsSections } from "../../slots/settings.js";
import { BackupSettings } from "./BackupSettings.js";
import { StorageSettings } from "./StorageSettings.js";

settingsSections.register({ id: "backup", order: 60, label: "Backup", render: (view) => <BackupSettings view={view} /> });
settingsSections.register({ id: "storage", order: 61, label: "Storage", render: () => <StorageSettings /> });
