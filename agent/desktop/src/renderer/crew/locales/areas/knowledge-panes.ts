/**
 * English text of the profile tab row's More menu, the file pane beside the chat, a reply's
 * attachments gallery, the palette's Skills command and memory's "added by you"; and the same
 * keys in every other language Crew ships. Merged into each pack.
 */
import type { LocaleCode } from "../index.js";

export const knowledgePanesEn = {
  "tabs.more": "More",
  "tabs.moreSections": "More sections",
  "tabs.moreNamed": "More sections: {names}",
  "filePane.saveCopy": "Save a copy",
  "filePane.saved": "Saved to {path}",
  "filePane.saveFailed": "Couldn't save: {problem}",
  "filePane.rows": "Showing the first {shown} of {total} rows.",
  "filePane.truncated": "Only the start of this file is shown.",
  "memory.addedByYou": "added by you",
  "palette.skills": "Skills",
  "palette.skillsKeyword": "Skill Finder",
  "attach.label": "Attachments",
  "attach.count.one": "{count} attachment",
  "attach.count.other": "{count} attachments",
  "attach.open": "Open {name}",
  "attach.image": "Image",
  "attach.play": "Play {name}",
  "attach.folder": "Folder {name}",
  "attach.folderEmpty": "Empty folder",
  "attach.firstFiles": "Only the first files are listed",
  "attach.showMore": "Show {count} more",
  "attach.showLess": "Show less",
  "attach.previous": "Previous",
  "attach.next": "Next",
  "attach.position": "{index} of {total}",
  "attach.openOriginal": "Open original",
} as const;

type Key = keyof typeof knowledgePanesEn;
/** One language's text; Polish, Russian and Ukrainian add the `.few` and `.many` plural forms. */
export type KnowledgePanesPack = Record<Key, string> & { readonly [plural: `${string}.${"few" | "many"}`]: string };

const pack = (values: string[], plurals: Record<string, string> = {}): KnowledgePanesPack => {
  const keys = Object.keys(knowledgePanesEn) as Key[];
  if (values.length !== keys.length) throw new Error(`A knowledge panes pack has ${values.length} texts for ${keys.length} keys.`);
  return { ...Object.fromEntries(keys.map((key, index) => [key, values[index]!])), ...plurals } as KnowledgePanesPack;
};

/** The same keys in every other language, in the order of `knowledgePanesEn`. */
export const knowledgePanesPacks: Record<Exclude<LocaleCode, "en">, KnowledgePanesPack> = {
  "de": pack(["Mehr", "Weitere Bereiche", "Weitere Bereiche: {names}", "Kopie speichern", "Gespeichert unter {path}", "Speichern fehlgeschlagen: {problem}", "Die ersten {shown} von {total} Zeilen werden angezeigt.", "Nur der Anfang dieser Datei wird angezeigt.", "von dir hinzugefügt", "Fähigkeiten", "Fähigkeitenfinder", "Anhänge", "{count} Anhang", "{count} Anhänge", "{name} öffnen", "Bild", "{name} abspielen", "Ordner {name}", "Leerer Ordner", "Nur die ersten Dateien werden aufgeführt", "{count} weitere anzeigen", "Weniger anzeigen", "Zurück", "Weiter", "{index} von {total}", "Original öffnen"]),
  "es": pack(["Más", "Más secciones", "Más secciones: {names}", "Guardar una copia", "Guardado en {path}", "No se pudo guardar: {problem}", "Se muestran las primeras {shown} de {total} filas.", "Solo se muestra el inicio de este archivo.", "añadido por ti", "Habilidades", "Buscador de habilidades", "Adjuntos", "{count} adjunto", "{count} adjuntos", "Abrir {name}", "Imagen", "Reproducir {name}", "Carpeta {name}", "Carpeta vacía", "Solo se listan los primeros archivos", "Mostrar {count} más", "Mostrar menos", "Anterior", "Siguiente", "{index} de {total}", "Abrir original"]),
  "fa": pack(["بیشتر", "بخش‌های بیشتر", "بخش‌های بیشتر: {names}", "ذخیرهٔ یک نسخه", "در {path} ذخیره شد", "ذخیره نشد: {problem}", "{shown} ردیف اول از {total} ردیف نمایش داده می‌شود.", "فقط ابتدای این فایل نمایش داده می‌شود.", "افزوده‌شده توسط شما", "مهارت‌ها", "یابندهٔ مهارت", "پیوست‌ها", "{count} پیوست", "{count} پیوست", "باز کردن {name}", "تصویر", "پخش {name}", "پوشهٔ {name}", "پوشهٔ خالی", "فقط نخستین فایل‌ها فهرست شده‌اند", "نمایش {count} مورد دیگر", "نمایش کمتر", "قبلی", "بعدی", "{index} از {total}", "باز کردن نسخهٔ اصلی"]),
  "fr": pack(["Plus", "Autres sections", "Autres sections : {names}", "Enregistrer une copie", "Enregistré dans {path}", "Enregistrement impossible : {problem}", "Affichage des {shown} premières lignes sur {total}.", "Seul le début de ce fichier est affiché.", "ajouté par vous", "Compétences", "Explorateur de compétences", "Pièces jointes", "{count} pièce jointe", "{count} pièces jointes", "Ouvrir {name}", "Image", "Lire {name}", "Dossier {name}", "Dossier vide", "Seuls les premiers fichiers sont listés", "Afficher {count} de plus", "Afficher moins", "Précédent", "Suivant", "{index} sur {total}", "Ouvrir l'original"]),
  "hi": pack(["और", "और अनुभाग", "और अनुभाग: {names}", "एक प्रति सहेजें", "{path} में सहेजा गया", "सहेजा नहीं जा सका: {problem}", "{total} में से पहली {shown} पंक्तियाँ दिखाई जा रही हैं।", "इस फ़ाइल का केवल आरंभ दिखाया गया है।", "आपके द्वारा जोड़ा गया", "कौशल", "कौशल खोजक", "अटैचमेंट", "{count} अटैचमेंट", "{count} अटैचमेंट", "{name} खोलें", "चित्र", "{name} चलाएँ", "फ़ोल्डर {name}", "खाली फ़ोल्डर", "केवल पहली फ़ाइलें सूचीबद्ध हैं", "{count} और दिखाएँ", "कम दिखाएँ", "पिछला", "अगला", "{total} में से {index}", "मूल खोलें"]),
  "id": pack(["Lainnya", "Bagian lainnya", "Bagian lainnya: {names}", "Simpan salinan", "Disimpan ke {path}", "Tidak dapat menyimpan: {problem}", "Menampilkan {shown} baris pertama dari {total}.", "Hanya awal file ini yang ditampilkan.", "ditambahkan oleh Anda", "Keahlian", "Pencari keahlian", "Lampiran", "{count} lampiran", "{count} lampiran", "Buka {name}", "Gambar", "Putar {name}", "Folder {name}", "Folder kosong", "Hanya file pertama yang dicantumkan", "Tampilkan {count} lagi", "Tampilkan lebih sedikit", "Sebelumnya", "Berikutnya", "{index} dari {total}", "Buka file asli"]),
  "it": pack(["Altro", "Altre sezioni", "Altre sezioni: {names}", "Salva una copia", "Salvato in {path}", "Impossibile salvare: {problem}", "Sono mostrate le prime {shown} righe di {total}.", "È mostrato solo l'inizio di questo file.", "aggiunto da te", "Competenze", "Ricerca competenze", "Allegati", "{count} allegato", "{count} allegati", "Apri {name}", "Immagine", "Riproduci {name}", "Cartella {name}", "Cartella vuota", "Sono elencati solo i primi file", "Mostra altri {count}", "Mostra meno", "Precedente", "Successivo", "{index} di {total}", "Apri l'originale"]),
  "ja": pack(["その他", "その他のセクション", "その他のセクション: {names}", "コピーを保存", "{path} に保存しました", "保存できませんでした: {problem}", "{total} 行のうち最初の {shown} 行を表示しています。", "このファイルの先頭のみ表示しています。", "あなたが追加", "スキル", "スキルファインダー", "添付ファイル", "{count} 件の添付ファイル", "{count} 件の添付ファイル", "{name} を開く", "画像", "{name} を再生", "フォルダー {name}", "空のフォルダー", "最初のファイルのみ表示しています", "さらに {count} 件を表示", "表示を減らす", "前へ", "次へ", "{index} / {total}", "元のファイルを開く"]),
  "ko": pack(["더 보기", "다른 섹션", "다른 섹션: {names}", "사본 저장", "{path}에 저장됨", "저장할 수 없음: {problem}", "{total}개 행 중 처음 {shown}개를 표시합니다.", "이 파일의 앞부분만 표시됩니다.", "내가 추가함", "스킬", "스킬 찾기", "첨부 파일", "첨부 파일 {count}개", "첨부 파일 {count}개", "{name} 열기", "이미지", "{name} 재생", "폴더 {name}", "빈 폴더", "처음 몇 개의 파일만 표시됩니다", "{count}개 더 보기", "간단히 보기", "이전", "다음", "{index}/{total}", "원본 열기"]),
  "pl": pack(["Więcej", "Więcej sekcji", "Więcej sekcji: {names}", "Zapisz kopię", "Zapisano w {path}", "Nie udało się zapisać: {problem}", "Pokazano pierwsze {shown} z {total} wierszy.", "Pokazano tylko początek tego pliku.", "dodane przez ciebie", "Umiejętności", "Wyszukiwarka umiejętności", "Załączniki", "{count} załącznik", "{count} załącznika", "Otwórz {name}", "Obraz", "Odtwórz {name}", "Folder {name}", "Pusty folder", "Wymieniono tylko pierwsze pliki", "Pokaż jeszcze {count}", "Pokaż mniej", "Poprzedni", "Następny", "{index} z {total}", "Otwórz oryginał"],
    { "attach.count.few": "{count} załączniki", "attach.count.many": "{count} załączników" }),
  "pt-br": pack(["Mais", "Mais seções", "Mais seções: {names}", "Salvar uma cópia", "Salvo em {path}", "Não foi possível salvar: {problem}", "Mostrando as primeiras {shown} de {total} linhas.", "Só o início deste arquivo é mostrado.", "adicionado por você", "Habilidades", "Localizador de habilidades", "Anexos", "{count} anexo", "{count} anexos", "Abrir {name}", "Imagem", "Reproduzir {name}", "Pasta {name}", "Pasta vazia", "Só os primeiros arquivos estão listados", "Mostrar mais {count}", "Mostrar menos", "Anterior", "Próximo", "{index} de {total}", "Abrir original"]),
  "ru": pack(["Ещё", "Другие разделы", "Другие разделы: {names}", "Сохранить копию", "Сохранено в {path}", "Не удалось сохранить: {problem}", "Показаны первые {shown} из {total} строк.", "Показано только начало этого файла.", "добавлено вами", "Навыки", "Поиск навыков", "Вложения", "{count} вложение", "{count} вложения", "Открыть {name}", "Изображение", "Воспроизвести {name}", "Папка {name}", "Пустая папка", "Показаны только первые файлы", "Показать ещё {count}", "Показать меньше", "Назад", "Далее", "{index} из {total}", "Открыть оригинал"],
    { "attach.count.few": "{count} вложения", "attach.count.many": "{count} вложений" }),
  "th": pack(["เพิ่มเติม", "ส่วนอื่น ๆ", "ส่วนอื่น ๆ: {names}", "บันทึกสำเนา", "บันทึกไว้ที่ {path}", "บันทึกไม่ได้: {problem}", "แสดง {shown} แถวแรกจาก {total} แถว", "แสดงเฉพาะส่วนต้นของไฟล์นี้", "คุณเพิ่ม", "ทักษะ", "ตัวค้นหาทักษะ", "ไฟล์แนบ", "ไฟล์แนบ {count} รายการ", "ไฟล์แนบ {count} รายการ", "เปิด {name}", "รูปภาพ", "เล่น {name}", "โฟลเดอร์ {name}", "โฟลเดอร์ว่าง", "แสดงเฉพาะไฟล์แรก ๆ", "แสดงอีก {count} รายการ", "แสดงน้อยลง", "ก่อนหน้า", "ถัดไป", "{index} จาก {total}", "เปิดต้นฉบับ"]),
  "tr": pack(["Daha fazla", "Diğer bölümler", "Diğer bölümler: {names}", "Kopya kaydet", "{path} konumuna kaydedildi", "Kaydedilemedi: {problem}", "{total} satırın ilk {shown} satırı gösteriliyor.", "Bu dosyanın yalnızca başı gösteriliyor.", "sizin eklediğiniz", "Beceriler", "Beceri Bulucu", "Ekler", "{count} ek", "{count} ek", "{name} aç", "Görsel", "{name} oynat", "{name} klasörü", "Boş klasör", "Yalnızca ilk dosyalar listelenir", "{count} tane daha göster", "Daha az göster", "Önceki", "Sonraki", "{index} / {total}", "Orijinali aç"]),
  "uk": pack(["Ще", "Інші розділи", "Інші розділи: {names}", "Зберегти копію", "Збережено в {path}", "Не вдалося зберегти: {problem}", "Показано перші {shown} з {total} рядків.", "Показано лише початок цього файлу.", "додано вами", "Навички", "Пошук навичок", "Вкладення", "{count} вкладення", "{count} вкладення", "Відкрити {name}", "Зображення", "Відтворити {name}", "Тека {name}", "Порожня тека", "Показано лише перші файли", "Показати ще {count}", "Показати менше", "Назад", "Далі", "{index} з {total}", "Відкрити оригінал"],
    { "attach.count.few": "{count} вкладення", "attach.count.many": "{count} вкладень" }),
  "vi": pack(["Thêm", "Mục khác", "Mục khác: {names}", "Lưu một bản sao", "Đã lưu vào {path}", "Không lưu được: {problem}", "Đang hiển thị {shown} hàng đầu tiên trong {total} hàng.", "Chỉ hiển thị phần đầu của tệp này.", "do bạn thêm", "Kỹ năng", "Trình tìm kỹ năng", "Tệp đính kèm", "{count} tệp đính kèm", "{count} tệp đính kèm", "Mở {name}", "Hình ảnh", "Phát {name}", "Thư mục {name}", "Thư mục trống", "Chỉ liệt kê những tệp đầu tiên", "Hiện thêm {count}", "Ẩn bớt", "Trước", "Tiếp", "{index} trên {total}", "Mở bản gốc"]),
  "zh": pack(["更多", "更多部分", "更多部分: {names}", "保存副本", "已保存到 {path}", "无法保存: {problem}", "显示 {total} 行中的前 {shown} 行。", "仅显示此文件的开头部分。", "由你添加", "技能", "技能查找器", "附件", "{count} 个附件", "{count} 个附件", "打开 {name}", "图片", "播放 {name}", "文件夹 {name}", "空文件夹", "仅列出前几个文件", "再显示 {count} 个", "收起", "上一个", "下一个", "第 {index} 个, 共 {total} 个", "打开原文件"]),
  "zh-tw": pack(["更多", "更多區段", "更多區段: {names}", "儲存副本", "已儲存到 {path}", "無法儲存: {problem}", "顯示 {total} 列中的前 {shown} 列。", "僅顯示此檔案的開頭部分。", "由你新增", "技能", "技能搜尋器", "附件", "{count} 個附件", "{count} 個附件", "開啟 {name}", "圖片", "播放 {name}", "資料夾 {name}", "空資料夾", "僅列出前幾個檔案", "再顯示 {count} 個", "收合", "上一個", "下一個", "第 {index} 個, 共 {total} 個", "開啟原始檔案"]),
};
