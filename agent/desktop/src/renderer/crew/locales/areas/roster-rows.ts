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
} as const;

type Pack = Record<keyof typeof rosterRowsEn, string>;
const pack = (you: string, queued: string, teammate: string, pinned: string, call: string, model: string, working: string, waiting: string, unread: string, chip: string, needs: string, open: string): Pack => ({
  "roster.row.you": you, "roster.row.queuedCount": queued, "roster.row.waitingTeammate": teammate, "roster.row.pinned": pinned, "roster.row.onCall": call,
  "roster.row.model": model, "roster.section.working": working, "roster.section.waiting": waiting, "roster.section.unread": unread,
  "roster.section.queuedChip": chip, "roster.needsYou": needs, "roster.needsYou.open": open,
});

/** The same keys in every other language Crew ships. */
export const rosterRowsPacks: Record<Exclude<LocaleCode, "en">, Pack> = {
  "de": pack("Du: {text}", "{count} in der Warteschlange", "Wartet auf ein Teammitglied", "Angeheftet", "Im Anruf", "Modell: {model}", "{count} arbeiten", "{count} warten", "{count} ungelesen", "In der Warteschlange · {count}", "Braucht dich", "{name} antworten"),
  "es": pack("Tú: {text}", "{count} en cola", "Esperando a un compañero", "Fijado", "En una llamada", "Modelo: {model}", "{count} trabajando", "{count} esperando", "{count} sin leer", "En cola · {count}", "Te necesitan", "Responder a {name}"),
  "fa": pack("شما: {text}", "{count} در صف", "در انتظار یک هم‌تیمی", "سنجاق‌شده", "در تماس", "مدل: {model}", "{count} در حال کار", "{count} در انتظار", "{count} خوانده‌نشده", "در صف · {count}", "به شما نیاز دارد", "پاسخ به {name}"),
  "fr": pack("Vous : {text}", "{count} en attente", "Attend un coéquipier", "Épinglé", "En appel", "Modèle : {model}", "{count} au travail", "{count} en attente", "{count} non lus", "En file · {count}", "Vous attend", "Répondre à {name}"),
  "hi": pack("आप: {text}", "{count} कतार में", "एक साथी की प्रतीक्षा", "पिन किया गया", "कॉल पर", "मॉडल: {model}", "{count} काम कर रहे", "{count} प्रतीक्षा में", "{count} अपठित", "कतार में · {count}", "आपकी ज़रूरत है", "{name} को जवाब दें"),
  "id": pack("Anda: {text}", "{count} dalam antrean", "Menunggu rekan tim", "Disematkan", "Sedang menelepon", "Model: {model}", "{count} bekerja", "{count} menunggu", "{count} belum dibaca", "Antre · {count}", "Butuh Anda", "Jawab {name}"),
  "it": pack("Tu: {text}", "{count} in coda", "In attesa di un compagno", "Fissato", "In chiamata", "Modello: {model}", "{count} al lavoro", "{count} in attesa", "{count} non letti", "In coda · {count}", "Ti cercano", "Rispondi a {name}"),
  "ja": pack("あなた: {text}", "{count} 件待機中", "チームメイトを待っています", "ピン留め", "通話中", "モデル: {model}", "{count} 件作業中", "{count} 件待ち", "{count} 件未読", "待機中 · {count}", "対応が必要", "{name} に応答"),
  "ko": pack("나: {text}", "{count}개 대기 중", "팀원을 기다리는 중", "고정됨", "통화 중", "모델: {model}", "{count}개 작업 중", "{count}개 대기", "{count}개 읽지 않음", "대기 중 · {count}", "확인 필요", "{name}에 응답"),
  "pl": pack("Ty: {text}", "{count} w kolejce", "Czeka na członka zespołu", "Przypięty", "W rozmowie", "Model: {model}", "{count} pracuje", "{count} czeka", "{count} nieprzeczytane", "W kolejce · {count}", "Potrzebują cię", "Odpowiedz {name}"),
  "pt-br": pack("Você: {text}", "{count} na fila", "Esperando um colega", "Fixado", "Em chamada", "Modelo: {model}", "{count} trabalhando", "{count} esperando", "{count} não lidas", "Na fila · {count}", "Precisa de você", "Responder a {name}"),
  "ru": pack("Вы: {text}", "{count} в очереди", "Ждёт коллегу", "Закреплён", "На звонке", "Модель: {model}", "{count} работают", "{count} ждут", "{count} непрочитанных", "В очереди · {count}", "Нужно ваше внимание", "Ответить {name}"),
  "th": pack("คุณ: {text}", "{count} อยู่ในคิว", "รอเพื่อนร่วมทีม", "ปักหมุดแล้ว", "อยู่ในสาย", "โมเดล: {model}", "{count} กำลังทำงาน", "{count} กำลังรอ", "{count} ยังไม่อ่าน", "ในคิว · {count}", "รอคุณอยู่", "ตอบ {name}"),
  "tr": pack("Siz: {text}", "{count} sırada", "Bir takım arkadaşını bekliyor", "Sabitlendi", "Görüşmede", "Model: {model}", "{count} çalışıyor", "{count} bekliyor", "{count} okunmadı", "Sırada · {count}", "Size ihtiyaç var", "{name} yanıtla"),
  "uk": pack("Ви: {text}", "{count} у черзі", "Чекає на колегу", "Закріплено", "На дзвінку", "Модель: {model}", "{count} працюють", "{count} чекають", "{count} непрочитаних", "У черзі · {count}", "Потрібна ваша увага", "Відповісти {name}"),
  "vi": pack("Bạn: {text}", "{count} đang chờ", "Đang chờ đồng đội", "Đã ghim", "Đang gọi", "Mô hình: {model}", "{count} đang làm", "{count} đang chờ", "{count} chưa đọc", "Đang chờ · {count}", "Cần bạn", "Trả lời {name}"),
  "zh": pack("你: {text}", "{count} 个排队中", "正在等待队友", "已置顶", "通话中", "模型: {model}", "{count} 个工作中", "{count} 个等待中", "{count} 条未读", "排队中 · {count}", "需要你处理", "回复 {name}"),
  "zh-tw": pack("你: {text}", "{count} 個排隊中", "正在等待隊友", "已釘選", "通話中", "模型: {model}", "{count} 個工作中", "{count} 個等待中", "{count} 則未讀", "排隊中 · {count}", "需要你處理", "回覆 {name}"),
};
