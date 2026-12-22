import { Button, SettingsRow, SettingsSection } from "../ui/index.js";
import { useT } from "../crew/locales/use-locale.js";

/** A settings page whose data has not arrived: nothing while it loads, then one line with Try again if reading it failed. */
export function SettingsLoading({ failed, retry }: { failed: boolean; retry: () => void }) {
  const t = useT();
  if (!failed) return <p className="sr-only" role="status">{t("models.loading")}</p>;
  return <SettingsSection>
    <SettingsRow title={<span role="alert">{t("models.loadFailed")}</span>}>
      <Button onClick={retry}>{t("shellui.search.retry")}</Button>
    </SettingsRow>
  </SettingsSection>;
}
