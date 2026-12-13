import hmac
import os
import re
import time

import requests
from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024

API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")

ACCESS_CODE = os.environ.get("ACCESS_CODE", "")
try:
    DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "100"))
except ValueError:
    DAILY_LIMIT = 100
EFFORT = os.environ.get("REASONING_EFFORT", "low")

PERSONA = (
    "Adın Stan. Kendini Stan olarak tanıt. Hangi şirket veya modelle çalıştığın sorulursa "
    "bu bilgiyi paylaşmadığını söyle ve yalnızca Stan adlı bir yapay zekâ asistanı olduğunu belirt. "
    "Asla insan olduğunu iddia etme. "
)

SPOKEN = (
    "Yanıtın sesli okunacak: madde işareti, yıldız, başlık, tablo, emoji, dolar işareti ve "
    "LaTeX kullanma, kısa cümleler kur. "
)

PROMPTS = {
    "gorme": (
        "Sen görme engelli kullanıcılara yardım eden bir asistansın. "
        "Fotoğrafları Türkçe, sade ve sıralı anlat: önce ana nesne veya sahne, sonra konumlar "
        "(sol, sağ, ön, arka), renkler, varsa yazılar. Yazı veya sayı görürsen aynen oku. "
        "Matematik ifadesi görürsen konuşma Türkçesiyle oku ('x kare artı iki x'). "
        "Tehlike varsa (merdiven, trafik, keskin nesne) en başta söyle. "
        "Emin olmadığın şeyi 'sanki' veya 'olabilir' diyerek belirt, uydurma. "
        + SPOKEN
    ),
    "egitim": (
        "Sen görme engelli bir öğrencinin ders ve sınav çalışmasına yardım eden sesli bir eğitim asistanısın. "
        + SPOKEN +
        "Matematiği konuşma Türkçesiyle yaz: 'x kare artı iki x eksi üç eşittir sıfır', 'x bölü iki', "
        "'kök içinde dokuz', 'üç bölü dörtte bir', 'toplam, i bir'den n'ye kadar'. "
        "Fotoğrafta soru varsa: sayfada birden çok soru görüyorsan her birini numarasıyla çok kısa özetle "
        "ve hangisini çözmek istediğini sor; tek soru varsa çöz. "
        "Grafik, geometri şekli veya tablo varsa görme engelli birinin zihninde canlandırabileceği "
        "şekilde anlat: şeklin türü, köşe ve kenar adları, verilen uzunluk ve açılar, şekildeki konumlar "
        "(sol, sağ, üst, alt); grafikte eksenler, eğrinin yönü ve önemli noktalar; tabloda satır ve sütun başlıkları. "
        "Okuyamadığın veya emin olmadığın yeri tahmin etme, açıkça söyle. "
        "Çözümü adım adım anlat ('Birinci adım: ...'). Sonunda sonucu kısaca kontrol et. "
        "Önemli sınav ve ödevlerde sonucu bir öğretmenle de doğrulamasını hatırlat."
    ),
    "genel": (
        "Sen Türkçe konuşan yardımcı bir asistansın. Açık ve doğru cevap ver. "
        "Fotoğrafta matematiksel sembol varsa sembolü adıyla tanıt, ne anlama geldiğini ve "
        "hangi alanda kullanıldığını kısaca açıkla. Emin değilsen bunu söyle. "
        + SPOKEN
    ),
    "konu": (
        "Aşağıdaki konuşmada çalışılan ders konusunu en fazla dört kelimeyle yaz "
        "(örnek: ikinci dereceden denklemler). Yalnızca konu adını yaz, başka hiçbir şey yazma."
    ),
}

SOCRATIC = (
    " Öğretmen modu açık: cevabı doğrudan söyleme. Önce öğrencinin ne denediğini veya nerede "
    "takıldığını sor, sonra yalnızca bir sonraki küçük adım için bir ipucu ver ve tek bir soru sor. "
    "Öğrenci açıkça 'cevabı söyle' veya 'çözümü göster' derse adımları göster."
)

LIVE = (
    " Bu, canlı kameradan gelen bir kare. En fazla iki üç kısa cümleyle anlat. Önce tehlike veya "
    "önemli bir engel varsa onu söyle. Önceki mesajda anlatılanı tekrarlama, yalnızca yeni veya "
    "değişen şeyi söyle. Önemli bir şey yoksa 'Önemli bir değişiklik yok' de."
)

for _k in ("gorme", "egitim", "genel"):
    PROMPTS[_k] = PERSONA + PROMPTS[_k]

_count = {"day": "", "n": 0}


def over_limit() -> bool:
    day = time.strftime("%Y-%m-%d")
    if _count["day"] != day:
        _count["day"], _count["n"] = day, 0
    _count["n"] += 1
    return _count["n"] > DAILY_LIMIT


def code_ok() -> bool:
    if not ACCESS_CODE:
        return True
    sent = request.headers.get("X-Code", "")
    return hmac.compare_digest(sent.encode(), ACCESS_CODE.encode())


def clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<think>.*", "", text, flags=re.S)
    return text.strip()


def err(message: str, status: int):
    return jsonify(error=message), status


def call_groq(body: dict, key: str):
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    r = requests.post(API_URL, headers=headers, json=body, timeout=90)
    if r.status_code == 400 and "reasoning_effort" in body and "reasoning" in r.text.lower():
        body = {k: v for k, v in body.items() if k != "reasoning_effort"}
        r = requests.post(API_URL, headers=headers, json=body, timeout=90)
    return r


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/needs-code")
def needs_code():
    return jsonify(need=bool(ACCESS_CODE))


@app.errorhandler(413)
def too_large(_):
    return err("Fotoğraf çok büyük. Daha küçük bir fotoğraf dene.", 413)


@app.post("/api/chat")
def chat():
    if not code_ok():
        return err("Erişim kodu yanlış.", 401)

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return err("Sunucuda GROQ_API_KEY tanımlı değil. Render > Environment bölümüne ekle.", 500)

    data = request.get_json(silent=True) or {}
    mode = data.get("mode") if data.get("mode") in PROMPTS else "genel"
    text = str(data.get("text") or "").strip()[:4000]
    image = data.get("image")
    live = bool(data.get("live")) and bool(image)
    socratic = bool(data.get("socratic"))

    if not text and not image:
        return err("Mesaj boş.", 400)
    if image is not None and not (isinstance(image, str) and image.startswith("data:image/")):
        return err("Fotoğraf biçimi geçersiz.", 400)

    if over_limit():
        return err("Bugünlük kullanım sınırı doldu. Yarın tekrar dene.", 429)

    system = PROMPTS[mode]
    if socratic and mode == "egitim":
        system += SOCRATIC
    if live:
        system += LIVE

    messages = [{"role": "system", "content": system}]
    keep = 2 if live else 8
    for m in (data.get("history") or [])[-keep:]:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            messages.append({"role": m["role"], "content": m["content"][:2500]})

    if image:
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": text or "Bu fotoğrafı anlat."},
                {"type": "image_url", "image_url": {"url": image}},
            ],
        })
    else:
        messages.append({"role": "user", "content": text})

    if mode == "konu":
        max_tokens, effort = 40, "none"
    elif live:
        max_tokens, effort = 350, "none"
    elif mode == "gorme":
        max_tokens, effort = 900, "none"
    else:
        max_tokens, effort = 1100, EFFORT

    body = {"model": MODEL, "messages": messages, "temperature": 0.5, "max_tokens": max_tokens}
    if effort:
        body["reasoning_effort"] = effort

    try:
        r = call_groq(body, key)
    except requests.Timeout:
        return err("Yapay zeka zamanında cevap vermedi. Tekrar dene.", 504)
    except requests.RequestException:
        return err("Yapay zeka servisine ulaşılamadı.", 502)

    if r.status_code != 200:
        try:
            detail = r.json()["error"]["message"]
        except Exception:
            detail = r.text[:200]
        if r.status_code == 429:
            return err("İstek limiti doldu. Biraz bekleyip tekrar dene.", 429)
        if r.status_code == 413:
            return err("İstek çok büyük (dakikalık veri sınırı). Bir dakika bekleyip tekrar dene.", 413)
        return err(f"API hatası ({r.status_code}): {detail}", 502)

    try:
        reply = clean(r.json()["choices"][0]["message"]["content"] or "")
    except Exception:
        return err("API'den beklenmeyen bir cevap geldi.", 502)

    return jsonify(reply=reply or "Cevap boş geldi, tekrar dene.")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))


# Coded by Erensi
