import { useEffect, useRef, useState } from "react";
import { AvatarCrop } from "../../avatars/AvatarCrop.js";
import { Button, SettingsRow } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { useCrewFeatureEvent } from "../../view.js";
import { problemOf } from "../shell/api.js";
import { appearance } from "./api.js";

/** The person's own photo as a data URL, kept current; null when there is none. */
export function useProfilePhoto(): string | null {
  const [photo, setPhoto] = useState<string | null>(null);
  const load = () => void appearance.photo().then(setPhoto, () => setPhoto(null));
  useEffect(load, []);
  useCrewFeatureEvent("appearance", "photo", load);
  return photo;
}

/** Settings, General: Your photo, cropped to a square and kept as a file in Crew's data folder (the account row shows it). */
export function PhotoSetting({ report }: { report(problem: string): void }) {
  const t = useT();
  const photo = useProfilePhoto();
  const [file, setFile] = useState<File | null>(null);
  const input = useRef<HTMLInputElement>(null);
  return <SettingsRow title={t("appearance.photo.title")} description={t("appearance.photo.hint")}>
    {photo && <img className="crew-photo-avatar" src={photo} alt={t("appearance.photo.title")} />}
    <input ref={input} type="file" accept="image/png,image/jpeg,image/webp" hidden aria-label={t("appearance.photo.choose")}
      onChange={(event) => { const chosen = event.target.files?.[0]; event.target.value = ""; if (chosen) setFile(chosen); }} />
    <Button onClick={() => input.current?.click()}>{photo ? t("appearance.photo.change") : t("appearance.photo.choose")}</Button>
    {photo && <Button onClick={() => void appearance.setPhoto(null).catch((error) => report(problemOf(error)))}>{t("appearance.photo.remove")}</Button>}
    {file && <AvatarCrop file={file} close={() => setFile(null)} save={async (png) => {
      try { await appearance.setPhoto(png); report(""); } catch (error) { report(problemOf(error)); throw error; }
    }} />}
  </SettingsRow>;
}
