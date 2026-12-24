/** English text of the onboarding fixes (first run, setup import, credentials); per-language packs below, Dutch in nl/late.ts. */
import type { PackLocale } from "../index.js";

export const onboardXpEn = {
  "setup.note.unknownConnectors": "Left out, not in the connector list: {names}.",
  "setup.note.commandsLeftOut": "Left out, they would run a program on this computer: {names}.",
  "setup.review.fromAi": "From your AI",
  "setup.review.fromFile": "From the file",
} as const;

export const onboardXpPacks: Record<PackLocale, Record<keyof typeof onboardXpEn, string>> = {
  "de": {
    "setup.note.unknownConnectors": "Weggelassen, nicht in der Connector-Liste: {names}.",
    "setup.note.commandsLeftOut": "Weggelassen, sie würden ein Programm auf diesem Computer starten: {names}.",
    "setup.review.fromAi": "Von deiner KI",
    "setup.review.fromFile": "Aus der Datei",
  },
  "es": {
    "setup.note.unknownConnectors": "Omitidos, no están en la lista de conectores: {names}.",
    "setup.note.commandsLeftOut": "Omitidos, ejecutarían un programa en este ordenador: {names}.",
    "setup.review.fromAi": "De tu IA",
    "setup.review.fromFile": "Del archivo",
  },
  "fa": {
    "setup.note.unknownConnectors": "کنار گذاشته شد، در فهرست اتصال‌دهنده‌ها نیست: {names}.",
    "setup.note.commandsLeftOut": "کنار گذاشته شد، روی این رایانه برنامه‌ای اجرا می‌کردند: {names}.",
    "setup.review.fromAi": "از هوش مصنوعی شما",
    "setup.review.fromFile": "از فایل",
  },
  "fr": {
    "setup.note.unknownConnectors": "Laissés de côté, absents de la liste des connecteurs : {names}.",
    "setup.note.commandsLeftOut": "Laissés de côté, ils lanceraient un programme sur cet ordinateur : {names}.",
    "setup.review.fromAi": "De votre IA",
    "setup.review.fromFile": "Du fichier",
  },
  "hi": {
    "setup.note.unknownConnectors": "छोड़ दिए गए, कनेक्टर सूची में नहीं हैं: {names}.",
    "setup.note.commandsLeftOut": "छोड़ दिए गए, ये इस कंप्यूटर पर कोई प्रोग्राम चलाते: {names}.",
    "setup.review.fromAi": "आपके AI से",
    "setup.review.fromFile": "फ़ाइल से",
  },
  "id": {
    "setup.note.unknownConnectors": "Dilewati, tidak ada di daftar konektor: {names}.",
    "setup.note.commandsLeftOut": "Dilewati, ini akan menjalankan program di komputer ini: {names}.",
    "setup.review.fromAi": "Dari AI-mu",
    "setup.review.fromFile": "Dari file",
  },
  "it": {
    "setup.note.unknownConnectors": "Esclusi, non sono nell'elenco dei connettori: {names}.",
    "setup.note.commandsLeftOut": "Esclusi, avvierebbero un programma su questo computer: {names}.",
    "setup.review.fromAi": "Dalla tua IA",
    "setup.review.fromFile": "Dal file",
  },
  "ja": {
    "setup.note.unknownConnectors": "コネクタの一覧にないため除外しました: {names}。",
    "setup.note.commandsLeftOut": "このコンピュータでプログラムを実行するため除外しました: {names}。",
    "setup.review.fromAi": "AI から",
    "setup.review.fromFile": "ファイルから",
  },
  "ko": {
    "setup.note.unknownConnectors": "커넥터 목록에 없어 제외했습니다: {names}.",
    "setup.note.commandsLeftOut": "이 컴퓨터에서 프로그램을 실행하게 되어 제외했습니다: {names}.",
    "setup.review.fromAi": "AI에서",
    "setup.review.fromFile": "파일에서",
  },
  "pl": {
    "setup.note.unknownConnectors": "Pominięte, nie ma ich na liście konektorów: {names}.",
    "setup.note.commandsLeftOut": "Pominięte, uruchamiałyby program na tym komputerze: {names}.",
    "setup.review.fromAi": "Od Twojej AI",
    "setup.review.fromFile": "Z pliku",
  },
  "pt-br": {
    "setup.note.unknownConnectors": "Deixados de fora, não estão na lista de conectores: {names}.",
    "setup.note.commandsLeftOut": "Deixados de fora, eles executariam um programa neste computador: {names}.",
    "setup.review.fromAi": "Da sua IA",
    "setup.review.fromFile": "Do arquivo",
  },
  "ru": {
    "setup.note.unknownConnectors": "Пропущены, их нет в списке коннекторов: {names}.",
    "setup.note.commandsLeftOut": "Пропущены, они запускали бы программу на этом компьютере: {names}.",
    "setup.review.fromAi": "От вашего ИИ",
    "setup.review.fromFile": "Из файла",
  },
  "th": {
    "setup.note.unknownConnectors": "ข้ามไป ไม่อยู่ในรายการตัวเชื่อมต่อ: {names}",
    "setup.note.commandsLeftOut": "ข้ามไป เพราะจะเรียกใช้โปรแกรมบนคอมพิวเตอร์เครื่องนี้: {names}",
    "setup.review.fromAi": "จาก AI ของคุณ",
    "setup.review.fromFile": "จากไฟล์",
  },
  "tr": {
    "setup.note.unknownConnectors": "Atlandı, bağlayıcı listesinde yok: {names}.",
    "setup.note.commandsLeftOut": "Atlandı, bu bilgisayarda bir program çalıştırırlardı: {names}.",
    "setup.review.fromAi": "Yapay zekandan",
    "setup.review.fromFile": "Dosyadan",
  },
  "uk": {
    "setup.note.unknownConnectors": "Пропущено, їх немає в списку конекторів: {names}.",
    "setup.note.commandsLeftOut": "Пропущено, вони запускали б програму на цьому комп'ютері: {names}.",
    "setup.review.fromAi": "Від вашого ШІ",
    "setup.review.fromFile": "З файлу",
  },
  "vi": {
    "setup.note.unknownConnectors": "Đã bỏ qua, không có trong danh sách trình kết nối: {names}.",
    "setup.note.commandsLeftOut": "Đã bỏ qua, chúng sẽ chạy một chương trình trên máy tính này: {names}.",
    "setup.review.fromAi": "Từ AI của bạn",
    "setup.review.fromFile": "Từ tệp",
  },
  "zh": {
    "setup.note.unknownConnectors": "已略过，不在连接器列表中：{names}。",
    "setup.note.commandsLeftOut": "已略过，它们会在这台电脑上运行程序：{names}。",
    "setup.review.fromAi": "来自你的 AI",
    "setup.review.fromFile": "来自文件",
  },
  "zh-tw": {
    "setup.note.unknownConnectors": "已略過，不在連接器清單中：{names}。",
    "setup.note.commandsLeftOut": "已略過，它們會在這台電腦上執行程式：{names}。",
    "setup.review.fromAi": "來自你的 AI",
    "setup.review.fromFile": "來自檔案",
  },
};
