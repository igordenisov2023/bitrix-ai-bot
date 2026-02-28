# app/main.py — ПРОДАКШЕН-ВЕРСИЯ С ЛИДОГЕНЕРАЦИЕЙ ДЛЯ ZEON (ИСПРАВЛЕННАЯ)
import os, logging, time, requests, re, urllib.parse, json
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, BackgroundTasks
from pydantic import BaseModel
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
import chromadb

# === Логирование ===
logging.basicConfig(
    level=logging.INFO,
    format='📝 %(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    force=True
)
logger = logging.getLogger(__name__)

# === Глобальные ===
chroma_client = None
collection = None
embeddings = None
llm = None

# === Конфиг из env ===
BITRIX_WEBHOOK_URL = os.getenv("BITRIX_WEBHOOK_URL", "").strip().rstrip('/')
BOT_ID = os.getenv("BOT_ID", "").strip()
CLIENT_ID = os.getenv("CLIENT_ID", "").strip()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
CHROMA_HOST = os.getenv("CHROMA_DB_HOST", "chromadb")
CHROMA_PORT = int(os.getenv("CHROMA_DB_PORT", "8000"))
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-minilm:l6-v2")

# === Промпт RAG ===
RAG_PROMPT = """Ты — помощник службы поддержки и продаж для русскоязычных клиентов.
🔹 ОТВЕЧАЙ СТРОГО НА РУССКОМ ЯЗЫКЕ.
🔹 Используй предоставленный контекст из CRM и базы знаний.
🔹 Если клиент хочет купить — вежливо запроси номер телефона.
🔹 Только русский язык, дружелюбный тон.
Контекст: {context}
Вопрос: {question}
Ответ на русском:"""

# === Простое хранилище состояний диалогов (in-memory) ===
dialog_states: Dict[str, Dict[str, Any]] = {}

# === Lifecycle ===
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Запуск AI-бота с лидогенерацией...")
    init_components()
    yield
    logger.info("🛑 Остановка...")

def init_components():
    """Подключение к ChromaDB и Ollama с повторными попытками"""
    global chroma_client, collection, embeddings, llm
    
    # 🔁 Retry-логика для ChromaDB
    max_retries = 5
    for attempt in range(max_retries):
        try:
            logger.info(f"🔗 Попытка {attempt+1}/{max_retries}: ChromaDB {CHROMA_HOST}:{CHROMA_PORT}")
            chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
            chroma_client.heartbeat()
            try: chroma_client.delete_collection(name="products")
            except: pass
            collection = chroma_client.get_or_create_collection(name="products")
            logger.info("✅ ChromaDB подключен")
            break
        except Exception as e:
            if attempt == max_retries - 1:
                logger.error(f"❌ Не удалось подключиться к ChromaDB: {e}", exc_info=True)
                return
            logger.warning(f"⚠️ Попытка {attempt+1} не удалась, ждём 3 сек...")
            time.sleep(3)
    
    # 🔁 Инициализация Ollama
    try:
        logger.info(f"🔤 Загрузка эмбеддингов: {EMBEDDING_MODEL}")
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
        
        logger.info(f"🤖 Загрузка LLM: {LLM_MODEL}")
        llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.3)
        
        logger.info("✅ RAG компоненты инициализированы")
    except Exception as e:
        logger.error(f"❌ Ошибка инициализации Ollama: {e}", exc_info=True)

# === FastAPI приложение ===
app = FastAPI(title="AI Bot for Zeon Sales", version="1.2.0", lifespan=lifespan)

# === Pydantic модели ===
class BitrixData(BaseModel):
    DIALOG_ID: str
    MESSAGE: str
    USER_ID: Optional[int] = None

class BitrixRequest(BaseModel):
    event: str
    data: BitrixData

# === Эндпоинты ===
@app.get("/")
async def root():
    return {"status": "ok", "service": "ai-bot", "version": "1.2.0 (fixed dialog flow)"}

@app.get("/health")
async def health():
    """Подробная проверка здоровья сервисов"""
    status = {"status": "ok"}
    try:
        if requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5).status_code == 200:
            status["ollama"] = "connected"
    except: status["ollama"] = "error"
    try:
        if chroma_client:
            chroma_client.heartbeat()
            status["chromadb"] = "connected"
    except: status["chromadb"] = "error"
    return status

# === 🔑 ФУНКЦИЯ: Определение намерения купить ===
def is_buy_intent(message: str) -> bool:
    """Определяет, хочет ли клиент купить/заказать Zeon"""
    keywords = [
        'купить', 'заказать', 'приобрести', 'оформить', 'хочу', 'желаю',
        'куплю', 'закажу', 'возьму', 'нужен', 'нужна', 'нужно',
        'оформить заявку', 'оставить заявку', 'связаться', 'менеджер',
        'купить zeon', 'заказать zeon', 'купить атс', 'заказать атс'
    ]
    msg_lower = message.lower()
    return any(kw in msg_lower for kw in keywords)

# === 🔑 ФУНКЦИЯ: Определение вопроса о тарифах/продукте ===
def is_product_question(message: str) -> bool:
    """Определяет, спрашивает ли пользователь о товарах/тарифах"""
    keywords = ['тариф', 'цена', 'стоимость', 'товар', 'продукт', 'услуга', 'zeon', 'ип атс', 'атс', 'какие', 'сколько стоит', 'расскажи', 'напиши', 'информация']
    return any(kw in message.lower() for kw in keywords)

# === 🔑 ФУНКЦИЯ: Извлечение номера телефона из сообщения ===
def extract_phone_number(message: str) -> Optional[str]:
    """Извлекает и валидирует номер телефона (российский формат)"""
    # Очищаем от лишних символов
    cleaned = re.sub(r'[^\d+]', '', message)
    
    # Паттерны для российских номеров
    patterns = [
        r'^\+7\d{10}$',
        r'^7\d{10}$',
        r'^8\d{10}$',
        r'^\d{10,11}$'
    ]
    
    for pattern in patterns:
        if re.match(pattern, cleaned):
            phone = cleaned
            # Нормализация к формату +7
            if phone.startswith('8'):
                phone = '+7' + phone[1:]
            elif phone.startswith('7') and not phone.startswith('+'):
                phone = '+' + phone
            elif len(phone) == 10:
                phone = '+7' + phone
            return phone
    
    return None

# === 🔑 ФУНКЦИЯ: Создание лида в Bitrix24 CRM ===
def create_lead_in_crm(dialog_id: str, phone: str, product_info: str, customer_message: str) -> Optional[int]:
    """Создаёт лид в Bitrix24 CRM через crm.lead.add"""
    if not BITRIX_WEBHOOK_URL:
        logger.error("❌ BITRIX_WEBHOOK_URL не задан")
        return None
    
    try:
        url = f"{BITRIX_WEBHOOK_URL.rstrip('/')}/crm.lead.add.json"
        
        # Формируем данные лида
        lead_data = {
            "fields": {
                "TITLE": f"Заявка на Zeon от {dialog_id}",
                "NAME": f"Клиент из чата {dialog_id}",
                "PHONE": [{"VALUE": phone, "VALUE_TYPE": "WORK"}],
                "SOURCE_ID": "BOT",
                "SOURCE_DESCRIPTION": "AI Bot via Telegram/OpenLines",
                "COMMENTS": f"""
🤖 Заявка от AI-бота
📱 Телефон: {phone}
💬 Запрос клиента: {customer_message}
📦 Товар: {product_info}
🔗 Диалог: {dialog_id}
                """.strip(),
                "STATUS_ID": "NEW",
                "OPENED": "Y"
            },
            "params": {"REGISTER_SONET_EVENT": "Y"}
        }
        
        logger.info(f"📡 Создание лида в CRM: {url[:80]}...")
        resp = requests.post(url, json=lead_data, timeout=30)
        resp.raise_for_status()
        
        result = resp.json()
        lead_id = result.get('result')
        
        if lead_id:
            logger.info(f"✅ Лид создан в CRM: ID={lead_id}")
            return lead_id
        else:
            logger.error(f"❌ Ошибка создания лида: {result}")
            return None
            
    except Exception as e:
        logger.error(f"❌ Ошибка при создании лида: {e}", exc_info=True)
        return None

# === 🔑 ФУНКЦИЯ: Получение товаров из Bitrix24 CRM ===
def fetch_products_from_crm() -> List[Dict[str, Any]]:
    """Получает актуальные товары из Bitrix24 CRM"""
    if not BITRIX_WEBHOOK_URL:
        return []
    try:
        url = f"{BITRIX_WEBHOOK_URL.rstrip('/')}/crm.product.list.json"
        payload = {
            "select": ["ID", "NAME", "PRICE", "DETAIL_TEXT", "PREVIEW_TEXT", "ACTIVE"],
            "filter": {"ACTIVE": "Y"},
            "order": {"NAME": "ASC"}
        }
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        result = resp.json()
        products = result.get('result', [])
        logger.info(f"📦 Получено {len(products)} активных товаров из CRM")
        return products
    except Exception as e:
        logger.error(f"❌ Ошибка получения товаров из CRM: {e}")
        return []

# === 🔑 ФУНКЦИЯ: Генерация ответа с поддержкой лидогенерации ===
def generate_answer(question: str, dialog_id: str) -> Dict[str, Any]:
    """Генерация ответа с гибкой обработкой диалога"""
    if not llm:
        return {"success": False, "answer": "Система временно недоступна"}
    
    # 🔹 Проверяем состояние диалога (ждём номер телефона?)
    state = dialog_states.get(dialog_id, {})
    
    # 🔹 Авто-очистка старых состояний (> 10 минут)
    if state and state.get("timestamp"):
        if time.time() - state.get("timestamp", 0) > 600:  # 10 минут
            logger.info(f"🗑️ Очищено устаревшее состояние для {dialog_id}")
            dialog_states.pop(dialog_id, None)
            state = {}
    
    # 🔹 Если ждём номер телефона — обрабатываем ввод
    if state.get("waiting_for_phone"):
        # 🔑 ПРОВЕРКА: хочет ли пользователь задать другой вопрос?
        if is_product_question(question):
            # Очищаем состояние и отвечаем на вопрос
            dialog_states.pop(dialog_id, None)
            logger.info(f"🔄 Пользователь задал вопрос вместо телефона: {question[:50]}")
            # Продолжаем обычную обработку вопроса ниже
        
        # Проверяем явную отмену
        elif any(kw in question.lower() for kw in ['отмена', 'cancel', 'нет', 'не хочу', 'хватит', 'стоп', 'передумал', 'достаточно', 'не надо']):
            dialog_states.pop(dialog_id, None)
            return {"success": True, "answer": "Хорошо, отменил оформление заявки. Чем ещё могу помочь?"}
        
        else:
            # Пробуем извлечь номер телефона
            phone = extract_phone_number(question)
            if phone:
                # ✅ Номер получен — создаём лид
                product_info = state.get("product_info", "Zeon IP АТС")
                lead_id = create_lead_in_crm(dialog_id, phone, product_info, state.get("original_message", ""))
                
                # 🔑 Очищаем состояние
                dialog_states.pop(dialog_id, None)
                
                if lead_id:
                    answer = f"""✅ Спасибо! Ваша заявка принята.

📋 Детали:
• Товар: {product_info}
• Телефон: {phone}
• Номер заявки: #{lead_id}

👨‍💼 Менеджер свяжется с вами в течение 15 минут в рабочее время.

Есть ли ещё вопросы?"""
                else:
                    answer = "✅ Номер принят! Наш менеджер скоро свяжется с вами. Есть ли ещё вопросы?"
                
                logger.info(f"🎯 Лид оформлен: {phone} → CRM ID={lead_id}")
                return {"success": True, "answer": answer, "lead_created": True}
            else:
                # ❌ Номер не распознан — просим повторить
                answer = """📱 Я не распознал номер телефона.

Пожалуйста, введите в одном из форматов:
• +7 9XX XXX-XX-XX
• 8 9XX XXX-XX-XX
• +79XXXXXXXXX

Или напишите 'отмена', если передумали.
Или задайте свой вопрос — я отвечу!"""
                return {"success": True, "answer": answer, "waiting_for_phone": True}
    
    # 🔹 Если вопрос о покупке — запрашиваем телефон
    if is_buy_intent(question):
        dialog_states[dialog_id] = {
            "waiting_for_phone": True,
            "original_message": question,
            "product_info": "Zeon IP АТС",
            "timestamp": time.time()
        }
        
        answer = """🎉 Отлично, что вы заинтересовались Zeon!

Чтобы оформить заявку, пожалуйста, укажите ваш номер телефона для связи:

📱 Введите номер в формате:
• +7 9XX XXX-XX-XX
• или 8 9XX XXX-XX-XX

Менеджер свяжется с вами в течение 15 минут! ⏱️

(Напишите 'отмена', если передумали)"""
        
        logger.info(f"🛒 Запрошен телефон для лида: DIALOG_ID={dialog_id}")
        return {"success": True, "answer": answer, "waiting_for_phone": True}
    
    # 🔹 Обычный вопрос — RAG + CRM данные
    context_parts = []
    
    # Данные из CRM для товаров
    products = fetch_products_from_crm()
    if products and is_product_question(question):
        for p in products:
            name = p.get('NAME', 'Без названия')
            price = p.get('PRICE', '0')
            desc = p.get('DETAIL_TEXT') or p.get('PREVIEW_TEXT', '')
            context_parts.append(f"• {name} — {price} руб. {desc}".strip())
    
    # Данные из ChromaDB
    if collection and embeddings:
        try:
            results = collection.query(query_texts=[question], n_results=2, include=["documents", "metadatas"])
            for doc, meta in zip(results.get("documents",[[]])[0], results.get("metadatas",[[]])[0]):
                name = meta.get("name","") if meta else ""
                context_parts.append(f"[{name}] {doc}" if name else doc)
        except Exception as e:
            logger.warning(f"⚠️ Ошибка поиска в ChromaDB: {e}")
    
    context = "\n".join(context_parts) if context_parts else "Нет информации в базе знаний."
    
    # 🔁 Генерация ответа через LLM
    try:
        logger.info(f"🤖 Генерация ответа через {LLM_MODEL}...")
        prompt = RAG_PROMPT.format(context=context, question=question)
        answer = llm.invoke(prompt)
        
        if answer and isinstance(answer, str) and len(answer.strip()) > 10:
            if re.search(r'[\u4e00-\u9fff]', answer):
                logger.warning("⚠️ Китайские символы — перезапрос")
                answer = llm.invoke(f"Ответь ТОЛЬКО на русском: {question}. Контекст: {context[:300]}")
            logger.info(f"✅ LLM ответ получен ({len(answer)} симв.)")
            return {"success": True, "answer": answer.strip()}
        else:
            logger.warning("⚠️ LLM вернул пустой ответ")
            return {"success": False, "answer": "Извините, не удалось сгенерировать ответ. Попробуйте позже."}
            
    except Exception as e:
        logger.error(f"❌ LLM error: {e}", exc_info=True)
        return {"success": False, "answer": "Извините, произошла ошибка. Попробуйте позже."}

# === Вебхук (с поддержкой form-urlencoded) ===
@app.post("/bitrix-webhook")
async def webhook(request: Request, bg: BackgroundTasks):
    """
    Обработчик входящих сообщений от Битрикс24.
    Поддерживает: application/json И application/x-www-form-urlencoded
    """
    try:
        body = await request.body()
        
        # Пустой запрос — проверка вебхука
        if not body or not body.strip():
            logger.info("📥 Пустой запрос (проверка) — игнорируем")
            return {"status": "ok"}
        
        # 🔑 Определяем Content-Type
        content_type = request.headers.get("content-type", "").lower()
        
        if "application/json" in content_type:
            # JSON-формат (Open Lines)
            try:
                req = await request.json()
            except json.JSONDecodeError:
                logger.warning(f"⚠️ Invalid JSON: {body[:100]}")
                return {"status": "ok"}
            event = req.get("event")
            data = req.get("data", {})
            
        elif "application/x-www-form-urlencoded" in content_type:
            # 🔑 Form-urlencoded формат (исходящие вебхуки / внутренний чат)
            from urllib.parse import parse_qs, unquote
            decoded = unquote(body.decode("utf-8"))
            parsed = parse_qs(decoded)
            
            event = parsed.get("event", [None])[0]
            
            # Извлекаем DIALOG_ID и MESSAGE из data[...]
            dialog_id = None
            message = None
            for key, values in parsed.items():
                if "[DIALOG_ID]" in key and values:
                    dialog_id = values[0]
                elif "[MESSAGE]" in key and values:
                    message = values[0]
            
            data = {"DIALOG_ID": dialog_id, "MESSAGE": message}
            logger.debug(f"📦 Parsed form data: event={event}, data={data}")
            
        else:
            logger.warning(f"⚠️ Неизвестный Content-Type: {content_type}")
            return {"status": "ok"}
        
        # Обрабатываем только нужное событие
        if event != "ONIMBOTMESSAGEADD":
            logger.debug(f"📥 Игнорируем событие: {event}")
            return {"status": "ignored"}
        
        msg = (data.get("MESSAGE") or "").strip()
        dlg = data.get("DIALOG_ID")
        
        if not msg or not dlg:
            logger.warning(f"⚠️ Пустое сообщение или dialog_id: msg='{msg}', dlg='{dlg}'")
            return {"status": "ignored"}
        
        logger.info(f"💬 {msg[:100]} | DIALOG_ID: {dlg}")
        bg.add_task(process, msg, dlg)
        return {"status": "accepted"}
        
    except Exception as e:
        logger.error(f"❌ Webhook error: {e}", exc_info=True)
        return {"status": "error", "message": "Internal processing error"}

# === Отправка через imbot.message.add (GET + query params) ===
def send_to_bitrix(dialog_id: str, message: str) -> bool:
    """
    Отправка через imbot.message.add с параметрами в query string.
    """
    if not BITRIX_WEBHOOK_URL or not BOT_ID or not CLIENT_ID:
        logger.error(f"❌ Не заданы: BITRIX_WEBHOOK_URL='{BITRIX_WEBHOOK_URL}', BOT_ID='{BOT_ID}', CLIENT_ID='{CLIENT_ID}'")
        return False
    
    try:
        base_url = f"{BITRIX_WEBHOOK_URL}/imbot.message.add.json"
        
        params = {
            "BOT_ID": BOT_ID,
            "CLIENT_ID": CLIENT_ID,
            "DIALOG_ID": str(dialog_id).strip(),
            "MESSAGE": message,
        }
        
        query_string = '&'.join(f"{k}={urllib.parse.quote(str(v), safe='')}" for k, v in params.items())
        full_url = f"{base_url}?{query_string}"
        
        logger.info(f"📤 GET {full_url[:120]}...")
        logger.debug(f"📦 Params: {params}")
        
        resp = requests.get(full_url, timeout=30)
        resp.raise_for_status()
        
        result = resp.json()
        if result.get("result") is not False:
            logger.info(f"✅ Ответ успешно отправлен (ID={result.get('result')})")
            return True
        else:
            logger.error(f"❌ Ошибка API: {result}")
            return False
            
    except requests.exceptions.HTTPError as e:
        if e.response is not None:
            logger.error(f"❌ HTTP {e.response.status_code}: {e.response.text[:200]}")
        return False
    except Exception as e:
        logger.error(f"❌ Ошибка отправки: {e}", exc_info=True)
        return False

# === Обработчик сообщения (запускается в фоне) ===
def process(msg: str, dlg: str):
    """Основная логика обработки сообщения"""
    try:
        result = generate_answer(msg, dlg)
        send_to_bitrix(dlg, result["answer"])
    except Exception as e:
        logger.error(f"❌ Ошибка в process: {e}", exc_info=True)
        send_to_bitrix(dlg, "⚠️ Произошла ошибка. Наш технический специалист уже уведомлен.")

# === Запуск приложения ===
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=False)

