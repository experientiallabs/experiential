/** English text of skill export and importing a skill from a link. Per-language packs below (Dutch in nl/late.ts). */
import type { PackLocale } from "../index.js";

export const shell2EEn = {
  "shell2.skills.export": "Export as a .skill file",
  "shell2.skills.exported": "Exported {name}.",
  "shell2.skills.pasteLabel": "SKILL.md text or a link",
} as const;

type Pack = Record<keyof typeof shell2EEn, string>;
const pack = (values: readonly string[]): Pack => Object.fromEntries(Object.keys(shell2EEn).map((key, index) => [key, values[index]!])) as Pack;

/** The same keys in every other language Crew ships, in the order of `shell2EEn`. */
export const shell2EPacks: Record<PackLocale, Pack> = {
  "de": pack(["Als .skill-Datei exportieren", "{name} exportiert.", "SKILL.md-Text oder ein Link"]),
  "es": pack(["Exportar como archivo .skill", "{name} exportado.", "Texto de SKILL.md o un enlace"]),
  "fa": pack(["خروجی به‌صورت فایل .skill", "{name} خروجی گرفته شد.", "متن SKILL.md یا یک پیوند"]),
  "fr": pack(["Exporter en fichier .skill", "{name} exporté.", "Texte du SKILL.md ou un lien"]),
  "hi": pack([".skill फ़ाइल के रूप में निर्यात करें", "{name} निर्यात हुआ।", "SKILL.md का पाठ या एक लिंक"]),
  "id": pack(["Ekspor sebagai berkas .skill", "{name} diekspor.", "Teks SKILL.md atau tautan"]),
  "it": pack(["Esporta come file .skill", "{name} esportato.", "Testo di SKILL.md o un link"]),
  "ja": pack([".skill ファイルとして書き出す", "{name} を書き出しました。", "SKILL.md のテキストまたはリンク"]),
  "ko": pack([".skill 파일로 내보내기", "{name}을(를) 내보냈습니다.", "SKILL.md 텍스트 또는 링크"]),
  "pl": pack(["Eksportuj jako plik .skill", "Wyeksportowano: {name}.", "Tekst SKILL.md lub link"]),
  "pt-br": pack(["Exportar como arquivo .skill", "{name} exportado.", "Texto do SKILL.md ou um link"]),
  "ru": pack(["Экспортировать как файл .skill", "{name}: экспортировано.", "Текст SKILL.md или ссылка"]),
  "th": pack(["ส่งออกเป็นไฟล์ .skill", "ส่งออก {name} แล้ว", "ข้อความ SKILL.md หรือลิงก์"]),
  "tr": pack([".skill dosyası olarak dışa aktar", "{name} dışa aktarıldı.", "SKILL.md metni veya bir bağlantı"]),
  "uk": pack(["Експортувати як файл .skill", "{name}: експортовано.", "Текст SKILL.md або посилання"]),
  "vi": pack(["Xuất thành tệp .skill", "Đã xuất {name}.", "Nội dung SKILL.md hoặc một liên kết"]),
  "zh": pack(["导出为 .skill 文件", "已导出 {name}。", "SKILL.md 文本或链接"]),
  "zh-tw": pack(["匯出為 .skill 檔案", "已匯出 {name}。", "SKILL.md 文字或連結"]),
};
