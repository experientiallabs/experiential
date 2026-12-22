/** English text of a runner that died, the startup error, downloads, Point at Something, model families and the theme browser. Per-language packs below (Dutch in nl/late.ts). */
import type { PackLocale } from "../index.js";

export const shell2AEn = {
  "shell2.runner.title": "Stopped unexpectedly",
  "shell2.runner.cause": "{name}'s process stopped unexpectedly. Try again.",
  "shell2.startup.title": "{name} could not open",
  "shell2.startup.retry": "Try again",
  "shell2.startup.logs": "Open logs",
  "shell2.startup.quit": "Quit",
  "shell2.download.saveTitle": "Save download",
  "shell2.download.group": "Downloads",
  "shell2.download.ask": "Ask where to save each file",
  "shell2.download.open": "Open files when they finish",
  "shell2.download.openHint": "Otherwise the file is shown in its folder.",
  "shell2.point.menu": "Point at Something",
  "shell2.families.title": "Model families",
  "shell2.families.hint": "Unticked families are left out of model lists.",
  "shell2.palette.more": "More themes",
  "shell2.palette.browse": "Browse",
  "shell2.palette.title": "Themes",
  "shell2.palette.done": "Done",
  "appearance.palette.forest": "Forest",
  "appearance.palette.ocean": "Ocean",
  "appearance.palette.rose": "Rose",
  "appearance.palette.plum": "Plum",
  "appearance.palette.sand": "Sand",
  "appearance.palette.slate": "Slate",
  "appearance.palette.mint": "Mint",
  "appearance.palette.ember": "Ember",
} as const;

type Pack = Record<keyof typeof shell2AEn, string>;
const pack = (values: readonly string[]): Pack => Object.fromEntries(Object.keys(shell2AEn).map((key, index) => [key, values[index]!])) as Pack;

/** The same keys in every other language Crew ships, in the order of `shell2AEn`. */
export const shell2APacks: Record<PackLocale, Pack> = {
  "de": pack(["Unerwartet beendet", "Der Prozess von {name} wurde unerwartet beendet. Versuche es erneut.", "{name} konnte nicht geöffnet werden", "Erneut versuchen", "Protokolle öffnen", "Beenden", "Download sichern", "Downloads", "Bei jeder Datei fragen, wo sie gesichert wird", "Dateien nach dem Laden öffnen", "Sonst wird die Datei in ihrem Ordner gezeigt.", "Auf etwas zeigen", "Modellfamilien", "Nicht angehakte Familien fehlen in Modelllisten.", "Weitere Themen", "Durchsuchen", "Themen", "Fertig", "Wald", "Ozean", "Rose", "Pflaume", "Sand", "Schiefer", "Minze", "Glut"]),
  "es": pack(["Se detuvo de forma inesperada", "El proceso de {name} se detuvo de forma inesperada. Inténtalo de nuevo.", "{name} no se pudo abrir", "Reintentar", "Abrir registros", "Salir", "Guardar descarga", "Descargas", "Preguntar dónde guardar cada archivo", "Abrir los archivos al terminar", "Si no, el archivo se muestra en su carpeta.", "Señalar algo", "Familias de modelos", "Las familias sin marcar no aparecen en las listas de modelos.", "Más temas", "Explorar", "Temas", "Listo", "Bosque", "Océano", "Rosa", "Ciruela", "Arena", "Pizarra", "Menta", "Brasa"]),
  "fa": pack(["به‌طور ناگهانی متوقف شد", "فرایند {name} به‌طور ناگهانی متوقف شد. دوباره تلاش کنید.", "{name} باز نشد", "تلاش دوباره", "باز کردن گزارش‌ها", "خروج", "ذخیرهٔ بارگیری", "بارگیری‌ها", "برای هر فایل بپرس کجا ذخیره شود", "باز کردن فایل‌ها پس از پایان", "در غیر این صورت فایل در پوشه‌اش نشان داده می‌شود.", "اشاره به چیزی", "خانواده‌های مدل", "خانواده‌های بدون تیک در فهرست مدل‌ها نمی‌آیند.", "پوسته‌های بیشتر", "مرور", "پوسته‌ها", "انجام شد", "جنگل", "اقیانوس", "رز", "آلو", "شن", "سنگ لوح", "نعناع", "اخگر"]),
  "fr": pack(["Arrêt inattendu", "Le processus de {name} s'est arrêté de façon inattendue. Réessayez.", "{name} n'a pas pu s'ouvrir", "Réessayer", "Ouvrir les journaux", "Quitter", "Enregistrer le téléchargement", "Téléchargements", "Demander où enregistrer chaque fichier", "Ouvrir les fichiers une fois terminés", "Sinon, le fichier est affiché dans son dossier.", "Pointer quelque chose", "Familles de modèles", "Les familles non cochées n'apparaissent pas dans les listes de modèles.", "Plus de thèmes", "Parcourir", "Thèmes", "Terminé", "Forêt", "Océan", "Rose", "Prune", "Sable", "Ardoise", "Menthe", "Braise"]),
  "hi": pack(["अचानक रुक गया", "{name} की प्रक्रिया अचानक रुक गई। फिर से कोशिश करें।", "{name} नहीं खुल सका", "फिर से कोशिश करें", "लॉग खोलें", "बंद करें", "डाउनलोड सहेजें", "डाउनलोड", "हर फ़ाइल के लिए पूछें कि कहाँ सहेजें", "पूरी होने पर फ़ाइलें खोलें", "नहीं तो फ़ाइल उसके फ़ोल्डर में दिखाई जाती है।", "किसी चीज़ की ओर इशारा करें", "मॉडल परिवार", "बिना टिक वाले परिवार मॉडल सूचियों में नहीं दिखते।", "और थीम", "ब्राउज़ करें", "थीम", "हो गया", "वन", "समुद्र", "गुलाब", "आलूबुखारा", "रेत", "स्लेट", "पुदीना", "अंगार"]),
  "id": pack(["Berhenti tiba-tiba", "Proses {name} berhenti tiba-tiba. Coba lagi.", "{name} tidak bisa dibuka", "Coba lagi", "Buka log", "Keluar", "Simpan unduhan", "Unduhan", "Tanyakan lokasi simpan setiap berkas", "Buka berkas setelah selesai", "Jika tidak, berkas ditampilkan di foldernya.", "Tunjuk sesuatu", "Keluarga model", "Keluarga yang tidak dicentang tidak muncul di daftar model.", "Tema lainnya", "Jelajahi", "Tema", "Selesai", "Hutan", "Samudra", "Mawar", "Prem", "Pasir", "Batu tulis", "Mint", "Bara"]),
  "it": pack(["Interrotto all'improvviso", "Il processo di {name} si è interrotto all'improvviso. Riprova.", "Impossibile aprire {name}", "Riprova", "Apri i log", "Esci", "Salva download", "Download", "Chiedi dove salvare ogni file", "Apri i file al termine", "Altrimenti il file viene mostrato nella sua cartella.", "Indica qualcosa", "Famiglie di modelli", "Le famiglie non spuntate non compaiono negli elenchi dei modelli.", "Altri temi", "Sfoglia", "Temi", "Fine", "Foresta", "Oceano", "Rosa", "Prugna", "Sabbia", "Ardesia", "Menta", "Brace"]),
  "ja": pack(["予期せず停止しました", "{name} のプロセスが予期せず停止しました。もう一度お試しください。", "{name} を開けませんでした", "再試行", "ログを開く", "終了", "ダウンロードを保存", "ダウンロード", "ファイルごとに保存先を確認", "完了したらファイルを開く", "開かない場合はフォルダに表示します。", "何かを指し示す", "モデルファミリー", "チェックを外したファミリーはモデル一覧に表示されません。", "その他のテーマ", "参照", "テーマ", "完了", "フォレスト", "オーシャン", "ローズ", "プラム", "サンド", "スレート", "ミント", "エンバー"]),
  "ko": pack(["예기치 않게 멈춤", "{name}의 프로세스가 예기치 않게 멈췄습니다. 다시 시도하세요.", "{name}을(를) 열 수 없습니다", "다시 시도", "로그 열기", "종료", "다운로드 저장", "다운로드", "파일마다 저장 위치 묻기", "완료되면 파일 열기", "그렇지 않으면 파일이 있는 폴더를 보여 줍니다.", "무언가 가리키기", "모델 계열", "선택 해제한 계열은 모델 목록에 나오지 않습니다.", "테마 더 보기", "찾아보기", "테마", "완료", "숲", "바다", "로즈", "자두", "모래", "슬레이트", "민트", "불씨"]),
  "pl": pack(["Nieoczekiwanie zatrzymano", "Proces {name} nieoczekiwanie się zatrzymał. Spróbuj ponownie.", "Nie udało się otworzyć {name}", "Spróbuj ponownie", "Otwórz dzienniki", "Zakończ", "Zapisz pobrany plik", "Pobrane", "Pytaj, gdzie zapisać każdy plik", "Otwieraj pliki po pobraniu", "W przeciwnym razie plik jest pokazywany w swoim folderze.", "Wskaż coś", "Rodziny modeli", "Nieoznaczone rodziny nie pojawiają się na listach modeli.", "Więcej motywów", "Przeglądaj", "Motywy", "Gotowe", "Las", "Ocean", "Róża", "Śliwka", "Piasek", "Łupek", "Mięta", "Żar"]),
  "pt-br": pack(["Parou de forma inesperada", "O processo de {name} parou de forma inesperada. Tente de novo.", "Não foi possível abrir {name}", "Tentar de novo", "Abrir registros", "Sair", "Salvar download", "Downloads", "Perguntar onde salvar cada arquivo", "Abrir arquivos ao terminar", "Caso contrário, o arquivo é mostrado na pasta.", "Apontar para algo", "Famílias de modelos", "Famílias desmarcadas ficam fora das listas de modelos.", "Mais temas", "Explorar", "Temas", "Concluído", "Floresta", "Oceano", "Rosa", "Ameixa", "Areia", "Ardósia", "Menta", "Brasa"]),
  "ru": pack(["Неожиданно остановлено", "Процесс {name} неожиданно остановился. Попробуйте ещё раз.", "Не удалось открыть {name}", "Повторить", "Открыть журналы", "Выйти", "Сохранить загрузку", "Загрузки", "Спрашивать, куда сохранить каждый файл", "Открывать файлы после загрузки", "Иначе файл показывается в его папке.", "Указать на что-то", "Семейства моделей", "Семейства без отметки не показываются в списках моделей.", "Другие темы", "Обзор", "Темы", "Готово", "Лес", "Океан", "Роза", "Слива", "Песок", "Сланец", "Мята", "Угли"]),
  "th": pack(["หยุดโดยไม่คาดคิด", "กระบวนการของ {name} หยุดโดยไม่คาดคิด ลองอีกครั้ง", "เปิด {name} ไม่ได้", "ลองอีกครั้ง", "เปิดบันทึก", "ออก", "บันทึกไฟล์ที่ดาวน์โหลด", "ดาวน์โหลด", "ถามที่บันทึกทุกไฟล์", "เปิดไฟล์เมื่อดาวน์โหลดเสร็จ", "ถ้าไม่เปิด จะแสดงไฟล์ในโฟลเดอร์", "ชี้ไปที่บางอย่าง", "ตระกูลโมเดล", "ตระกูลที่ไม่ได้เลือกจะไม่แสดงในรายการโมเดล", "ธีมเพิ่มเติม", "เรียกดู", "ธีม", "เสร็จ", "ป่า", "มหาสมุทร", "กุหลาบ", "พลัม", "ทราย", "หินชนวน", "มินต์", "ถ่านไฟ"]),
  "tr": pack(["Beklenmedik şekilde durdu", "{name} işlemi beklenmedik şekilde durdu. Yeniden deneyin.", "{name} açılamadı", "Yeniden dene", "Günlükleri aç", "Çık", "İndirmeyi kaydet", "İndirilenler", "Her dosya için nereye kaydedileceğini sor", "Bitince dosyaları aç", "Aksi halde dosya klasöründe gösterilir.", "Bir şeyi işaret et", "Model aileleri", "İşaretsiz aileler model listelerinde yer almaz.", "Daha fazla tema", "Göz at", "Temalar", "Bitti", "Orman", "Okyanus", "Gül", "Erik", "Kum", "Arduvaz", "Nane", "Kor"]),
  "uk": pack(["Неочікувано зупинено", "Процес {name} неочікувано зупинився. Спробуйте ще раз.", "Не вдалося відкрити {name}", "Повторити", "Відкрити журнали", "Вийти", "Зберегти завантаження", "Завантаження", "Питати, куди зберегти кожен файл", "Відкривати файли після завантаження", "Інакше файл показується в його теці.", "Вказати на щось", "Сімейства моделей", "Сімейства без позначки не показуються у списках моделей.", "Інші теми", "Огляд", "Теми", "Готово", "Ліс", "Океан", "Троянда", "Слива", "Пісок", "Сланець", "М'ята", "Жар"]),
  "vi": pack(["Dừng bất ngờ", "Tiến trình của {name} dừng bất ngờ. Hãy thử lại.", "Không mở được {name}", "Thử lại", "Mở nhật ký", "Thoát", "Lưu tệp tải xuống", "Tải xuống", "Hỏi nơi lưu từng tệp", "Mở tệp khi tải xong", "Nếu không, tệp được hiện trong thư mục của nó.", "Chỉ vào thứ gì đó", "Họ mô hình", "Họ không được đánh dấu sẽ không có trong danh sách mô hình.", "Thêm chủ đề", "Duyệt", "Chủ đề", "Xong", "Rừng", "Đại dương", "Hồng", "Mận", "Cát", "Đá phiến", "Bạc hà", "Than hồng"]),
  "zh": pack(["意外停止", "{name} 的进程意外停止。请重试。", "无法打开 {name}", "重试", "打开日志", "退出", "保存下载", "下载", "每个文件都询问保存位置", "下载完成后打开文件", "否则在文件夹中显示该文件。", "指向某处", "模型系列", "未勾选的系列不会出现在模型列表中。", "更多主题", "浏览", "主题", "完成", "森林", "海洋", "玫瑰", "梅子", "沙色", "石板", "薄荷", "余烬"]),
  "zh-tw": pack(["意外停止", "{name} 的程序意外停止。請再試一次。", "無法開啟 {name}", "重試", "開啟記錄", "結束", "儲存下載", "下載", "每個檔案都詢問儲存位置", "下載完成後開啟檔案", "否則在檔案夾中顯示該檔案。", "指向某處", "模型系列", "未勾選的系列不會出現在模型清單中。", "更多主題", "瀏覽", "主題", "完成", "森林", "海洋", "玫瑰", "梅子", "沙色", "石板", "薄荷", "餘燼"]),
};
