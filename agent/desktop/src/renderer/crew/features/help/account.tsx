import type { ComponentProps } from "react";
import { BookOpen, CircleHelp, Download, Info, Keyboard, LifeBuoy, LogOut, MessageSquare, Sparkles } from "lucide-react";
import { AccountMenu, type AccountMenuItem } from "../../../components/AccountMenu.js";
import { openSettings } from "../../../components/SettingsDialog.js";
import { useT } from "../../locales/use-locale.js";
import { useCrewShell } from "../../shell.js";
import { useCrewView } from "../../view.js";
import { act, problemOf, requestReleaseNotes, updates, useUpdateStatus } from "../updates/api.js";
import { help } from "./api.js";
import { useProfilePhoto } from "../appearance/photo.js";

type Props = Omit<ComponentProps<typeof AccountMenu>, "items" | "endItems" | "backLabel" | "markLabel"> & {
  /** Signs out after the person confirms; the window then shows the sign-in screen. */
  signOut(): Promise<void>;
};

/**
 * Crew's account row menu: the shared menu with What's new, Help (docs, feedback, keyboard shortcuts,
 * all help, About), Check for updates with a dot while an update is on offer, and Sign out.
 */
export function CrewAccountMenu({ signOut, ...props }: Props) {
  const t = useT();
  const shell = useCrewShell();
  const view = useCrewView();
  const status = useUpdateStatus();
  const offered = status?.phase === "available" || status?.phase === "ready";
  const open = (kind: "docs" | "feedback") => void help.open(kind).catch((error) => view.report(problemOf(error)));
  const items: AccountMenuItem[] = [
    { id: "whats-new", label: t("help.menu.whatsNew"), icon: <Sparkles size={15} />, onSelect: requestReleaseNotes },
    { id: "help", label: t("tour.help"), icon: <CircleHelp size={15} />, items: [
      { id: "help-docs", label: t("help.menu.docs"), icon: <BookOpen size={15} />, onSelect: () => open("docs") },
      { id: "help-feedback", label: t("help.menu.feedback"), icon: <MessageSquare size={15} />, onSelect: () => open("feedback") },
      { id: "help-shortcuts", label: t("tour.shortcuts"), icon: <Keyboard size={15} />, onSelect: shell.openShortcuts },
      { id: "help-page", label: t("help.menu.allHelp"), icon: <LifeBuoy size={15} />, onSelect: () => openSettings("crew-help") },
      { id: "help-about", label: t("settings.about"), icon: <Info size={15} />, onSelect: () => openSettings("about") },
    ] },
    { id: "updates", label: offered ? t("help.menu.updateOffered") : t("help.menu.checkUpdates"), icon: <Download size={15} />, marked: offered,
      onSelect: () => {
        // On offer: Settings, About shows it with its Download or Install button. Otherwise check, and show the result there.
        if (!offered) void act(() => updates.check()).catch((error) => view.report(problemOf(error)));
        openSettings("crew-updates");
      } },
  ];
  const endItems: AccountMenuItem[] = props.connected || props.account ? [{ id: "sign-out", label: t("help.menu.signOut"), icon: <LogOut size={15} />,
    onSelect: () => void view.confirm({ title: t("help.signOut.title"), body: t("help.signOut.body"), action: t("help.menu.signOut") })
      .then((confirmed) => confirmed ? signOut() : undefined).catch((error) => view.report(problemOf(error))) }] : [];
  const photo = useProfilePhoto();
  return <AccountMenu {...props} avatar={photo} items={items} endItems={endItems} backLabel={t("help.menu.back")} markLabel={t("help.menu.updateOffered")} />;
}
