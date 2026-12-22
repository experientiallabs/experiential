/** English text of the sidebar's rows and sections (last lines, marks, collapsed sections, Needs you); and per-language packs. */
import type { LocaleCode } from "../index.js";

export const rosterRowsEn = {
  "roster.row.you": "You: {text}",
  "roster.row.queuedCount": "{count} queued",
  "roster.row.waitingTeammate": "Waiting on a teammate",
  "roster.row.pinned": "Pinned",
  "roster.row.onCall": "On a call",
  "roster.row.model": "Model: {model}",
  "roster.section.working": "{count} working",
  "roster.section.waiting": "{count} waiting",
  "roster.section.unread": "{count} unread",
  "roster.section.queuedChip": "Queued · {count}",
  "roster.needsYou": "Needs you",
  "roster.needsYou.open": "Answer {name}",
  "roster.thread.regenerate": "Regenerate title",
  "roster.threads.showAll": "Show all {count} threads",
  "roster.threads.showFewer": "Show fewer",
  "roster.threads.working": "Working · {count}",
  "roster.threads.recent": "Recent · {count}",
  "roster.inbox.pinnedThreads": "Pinned threads",
  "roster.bot.markAllRead": "Mark all conversations as read",
  "roster.bot.deleteArchived": "Delete archived threads ({count})…",
} as const;

type Pack = Record<keyof typeof rosterRowsEn, string>;
type ThreadKeys = "roster.thread.regenerate" | "roster.threads.showAll" | "roster.threads.showFewer" | "roster.threads.working" | "roster.threads.recent" | "roster.inbox.pinnedThreads" | "roster.bot.markAllRead" | "roster.bot.deleteArchived";
const threads = (regenerate: string, showAll: string, fewer: string, working: string, recent: string, pinned: string, readAll: string, deleteArchived: string): Record<ThreadKeys, string> => ({
  "roster.thread.regenerate": regenerate, "roster.threads.showAll": showAll, "roster.threads.showFewer": fewer, "roster.threads.working": working,
  "roster.threads.recent": recent, "roster.inbox.pinnedThreads": pinned, "roster.bot.markAllRead": readAll, "roster.bot.deleteArchived": deleteArchived,
});
const pack = (more: Record<ThreadKeys, string>, you: string, queued: string, teammate: string, pinned: string, call: string, model: string, working: string, waiting: string, unread: string, chip: string, needs: string, open: string): Pack => ({
  "roster.row.you": you, "roster.row.queuedCount": queued, "roster.row.waitingTeammate": teammate, "roster.row.pinned": pinned, "roster.row.onCall": call,
  "roster.row.model": model, "roster.section.working": working, "roster.section.waiting": waiting, "roster.section.unread": unread,
  "roster.section.queuedChip": chip, "roster.needsYou": needs, "roster.needsYou.open": open, ...more,
});

/** The same keys in every other language Crew ships. */
export const rosterRowsPacks: Record<Exclude<LocaleCode, "en">, Pack> = {
  "de": pack(threads("Titel neu erzeugen", "Alle {count} Threads zeigen", "Weniger zeigen", "Arbeitet · {count}", "Zuletzt · {count}", "Angeheftete Threads", "Alle Unterhaltungen als gelesen markieren", "Archivierte Threads löschen ({count})…"), "Du: {text}", "{count} in der Warteschlange", "Wartet auf ein Teammitglied", "Angeheftet", "Im Anruf", "Modell: {model}", "{count} arbeiten", "{count} warten", "{count} ungelesen", "In der Warteschlange · {count}", "Braucht dich", "{name} antworten"),
  "es": pack(threads("Regenerar título", "Mostrar los {count} hilos", "Mostrar menos", "Trabajando · {count}", "Recientes · {count}", "Hilos fijados", "Marcar todas las conversaciones como leídas", "Eliminar hilos archivados ({count})…"), "Tú: {text}", "{count} en cola", "Esperando a un compañero", "Fijado", "En una llamada", "Modelo: {model}", "{count} trabajando", "{count} esperando", "{count} sin leer", "En cola · {count}", "Te necesitan", "Responder a {name}"),
  "fa": pack(threads("ساخت دوباره عنوان", "نمایش همه {count} رشته", "نمایش کمتر", "در حال کار · {count}", "اخیر · {count}", "رشته‌های سنجاق‌شده", "علامت‌گذاری همه گفتگوها به عنوان خوانده‌شده", "حذف رشته‌های بایگانی‌شده ({count})…"), "شما: {text}", "{count} در صف", "در انتظار یک هم‌تیمی", "سنجاق‌شده", "در تماس", "مدل: {model}", "{count} در حال کار", "{count} در انتظار", "{count} خوانده‌نشده", "در صف · {count}", "به شما نیاز دارد", "پاسخ به {name}"),
  "fr": pack(threads("Régénérer le titre", "Afficher les {count} fils", "Afficher moins", "Au travail · {count}", "Récents · {count}", "Fils épinglés", "Marquer toutes les conversations comme lues", "Supprimer les fils archivés ({count})…"), "Vous : {text}", "{count} en attente", "Attend un coéquipier", "Épinglé", "En appel", "Modèle : {model}", "{count} au travail", "{count} en attente", "{count} non lus", "En file · {count}", "Vous attend", "Répondre à {name}"),
  "hi": pack(threads("शीर्षक फिर से बनाएं", "सभी {count} थ्रेड दिखाएं", "कम दिखाएं", "काम पर · {count}", "हाल के · {count}", "पिन किए गए थ्रेड", "सभी बातचीत पढ़ी हुई चिह्नित करें", "संग्रहीत थ्रेड हटाएं ({count})…"), "आप: {text}", "{count} कतार में", "एक साथी की प्रतीक्षा", "पिन किया गया", "कॉल पर", "मॉडल: {model}", "{count} काम कर रहे", "{count} प्रतीक्षा में", "{count} अपठित", "कतार में · {count}", "आपकी ज़रूरत है", "{name} को जवाब दें"),
  "id": pack(threads("Buat ulang judul", "Tampilkan semua {count} utas", "Tampilkan lebih sedikit", "Bekerja · {count}", "Terbaru · {count}", "Utas yang disematkan", "Tandai semua percakapan sudah dibaca", "Hapus utas yang diarsipkan ({count})…"), "Anda: {text}", "{count} dalam antrean", "Menunggu rekan tim", "Disematkan", "Sedang menelepon", "Model: {model}", "{count} bekerja", "{count} menunggu", "{count} belum dibaca", "Antre · {count}", "Butuh Anda", "Jawab {name}"),
  "it": pack(threads("Rigenera titolo", "Mostra tutti i {count} thread", "Mostra meno", "Al lavoro · {count}", "Recenti · {count}", "Thread fissati", "Segna tutte le conversazioni come lette", "Elimina i thread archiviati ({count})…"), "Tu: {text}", "{count} in coda", "In attesa di un compagno", "Fissato", "In chiamata", "Modello: {model}", "{count} al lavoro", "{count} in attesa", "{count} non letti", "In coda · {count}", "Ti cercano", "Rispondi a {name}"),
  "ja": pack(threads("タイトルを再生成", "{count} 件のスレッドをすべて表示", "表示を減らす", "作業中 · {count}", "最近 · {count}", "ピン留めしたスレッド", "すべての会話を既読にする", "アーカイブ済みスレッドを削除 ({count})…"), "あなた: {text}", "{count} 件待機中", "チームメイトを待っています", "ピン留め", "通話中", "モデル: {model}", "{count} 件作業中", "{count} 件待ち", "{count} 件未読", "待機中 · {count}", "対応が必要", "{name} に応答"),
  "ko": pack(threads("제목 다시 만들기", "스레드 {count}개 모두 보기", "간단히 보기", "작업 중 · {count}", "최근 · {count}", "고정된 스레드", "모든 대화를 읽음으로 표시", "보관된 스레드 삭제 ({count})…"), "나: {text}", "{count}개 대기 중", "팀원을 기다리는 중", "고정됨", "통화 중", "모델: {model}", "{count}개 작업 중", "{count}개 대기", "{count}개 읽지 않음", "대기 중 · {count}", "확인 필요", "{name}에 응답"),
  "pl": pack(threads("Wygeneruj tytuł ponownie", "Pokaż wszystkie wątki ({count})", "Pokaż mniej", "Pracuje · {count}", "Ostatnie · {count}", "Przypięte wątki", "Oznacz wszystkie rozmowy jako przeczytane", "Usuń zarchiwizowane wątki ({count})…"), "Ty: {text}", "{count} w kolejce", "Czeka na członka zespołu", "Przypięty", "W rozmowie", "Model: {model}", "{count} pracuje", "{count} czeka", "{count} nieprzeczytane", "W kolejce · {count}", "Potrzebują cię", "Odpowiedz {name}"),
  "pt-br": pack(threads("Gerar título de novo", "Mostrar os {count} tópicos", "Mostrar menos", "Trabalhando · {count}", "Recentes · {count}", "Tópicos fixados", "Marcar todas as conversas como lidas", "Excluir tópicos arquivados ({count})…"), "Você: {text}", "{count} na fila", "Esperando um colega", "Fixado", "Em chamada", "Modelo: {model}", "{count} trabalhando", "{count} esperando", "{count} não lidas", "Na fila · {count}", "Precisa de você", "Responder a {name}"),
  "ru": pack(threads("Создать заголовок заново", "Показать все треды ({count})", "Показать меньше", "В работе · {count}", "Недавние · {count}", "Закреплённые треды", "Отметить все разговоры прочитанными", "Удалить архивные треды ({count})…"), "Вы: {text}", "{count} в очереди", "Ждёт коллегу", "Закреплён", "На звонке", "Модель: {model}", "{count} работают", "{count} ждут", "{count} непрочитанных", "В очереди · {count}", "Нужно ваше внимание", "Ответить {name}"),
  "th": pack(threads("สร้างชื่อใหม่", "แสดงเธรดทั้ง {count} รายการ", "แสดงน้อยลง", "กำลังทำงาน · {count}", "ล่าสุด · {count}", "เธรดที่ปักหมุด", "ทำเครื่องหมายว่าอ่านทุกการสนทนาแล้ว", "ลบเธรดที่เก็บถาวร ({count})…"), "คุณ: {text}", "{count} อยู่ในคิว", "รอเพื่อนร่วมทีม", "ปักหมุดแล้ว", "อยู่ในสาย", "โมเดล: {model}", "{count} กำลังทำงาน", "{count} กำลังรอ", "{count} ยังไม่อ่าน", "ในคิว · {count}", "รอคุณอยู่", "ตอบ {name}"),
  "tr": pack(threads("Başlığı yeniden oluştur", "{count} ileti dizisinin tümünü göster", "Daha az göster", "Çalışıyor · {count}", "Son · {count}", "Sabitlenen ileti dizileri", "Tüm konuşmaları okundu işaretle", "Arşivlenen ileti dizilerini sil ({count})…"), "Siz: {text}", "{count} sırada", "Bir takım arkadaşını bekliyor", "Sabitlendi", "Görüşmede", "Model: {model}", "{count} çalışıyor", "{count} bekliyor", "{count} okunmadı", "Sırada · {count}", "Size ihtiyaç var", "{name} yanıtla"),
  "uk": pack(threads("Створити заголовок знову", "Показати всі треди ({count})", "Показати менше", "У роботі · {count}", "Нещодавні · {count}", "Закріплені треди", "Позначити всі розмови прочитаними", "Видалити архівні треди ({count})…"), "Ви: {text}", "{count} у черзі", "Чекає на колегу", "Закріплено", "На дзвінку", "Модель: {model}", "{count} працюють", "{count} чекають", "{count} непрочитаних", "У черзі · {count}", "Потрібна ваша увага", "Відповісти {name}"),
  "vi": pack(threads("Tạo lại tiêu đề", "Hiện tất cả {count} chủ đề", "Hiện ít hơn", "Đang làm · {count}", "Gần đây · {count}", "Chủ đề đã ghim", "Đánh dấu mọi cuộc trò chuyện là đã đọc", "Xóa chủ đề đã lưu trữ ({count})…"), "Bạn: {text}", "{count} đang chờ", "Đang chờ đồng đội", "Đã ghim", "Đang gọi", "Mô hình: {model}", "{count} đang làm", "{count} đang chờ", "{count} chưa đọc", "Đang chờ · {count}", "Cần bạn", "Trả lời {name}"),
  "zh": pack(threads("重新生成标题", "显示全部 {count} 个话题", "收起", "工作中 · {count}", "最近 · {count}", "已置顶的话题", "将所有对话标为已读", "删除已归档的话题 ({count})…"), "你: {text}", "{count} 个排队中", "正在等待队友", "已置顶", "通话中", "模型: {model}", "{count} 个工作中", "{count} 个等待中", "{count} 条未读", "排队中 · {count}", "需要你处理", "回复 {name}"),
  "zh-tw": pack(threads("重新產生標題", "顯示全部 {count} 個討論串", "收合", "工作中 · {count}", "最近 · {count}", "已釘選的討論串", "將所有對話標為已讀", "刪除已封存的討論串 ({count})…"), "你: {text}", "{count} 個排隊中", "正在等待隊友", "已釘選", "通話中", "模型: {model}", "{count} 個工作中", "{count} 個等待中", "{count} 則未讀", "排隊中 · {count}", "需要你處理", "回覆 {name}"),
};
