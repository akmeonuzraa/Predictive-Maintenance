"""Final pass on Arabic cache entries. Run: python -X utf8 scripts\\fix_ar_cache.py (Ollama running)"""
import json, os, re, time
from pathlib import Path
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
load_dotenv()
HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
PATH = ROOT / "data" / "explanations_cache.json"
FIELDS = ("probable_cause", "recommended_action", "urgency")
ALLOW = re.compile(r"(TRK-\d+|tool_wear|air_temp|process_temp|temp_diff|torque|power|rpm|shap|type)", re.I)
LEVEL_AR = {"faible": "منخفضة", "moyenne": "متوسطة", "élevée": "عالية", "elevee": "عالية", "critique": "حرجة"}

# Add the French sentences printed as UNRESOLVED at the end of a run here, with your Arabic translation.
# MANUAL = {
#     "Surcharge ou demande mécanique supérieure aux conditions normales.":
#         "حمل زائد أو طلب ميكانيكي يفوق الظروف العادية.",
# }
MANUAL = {
    "Surcharge ou demande mécanique supérieure aux conditions normales.":
        "حمل زائد أو طلب ميكانيكي يفوق الظروف العادية.",
    "Inspecter les composants fortement sollicités, ajuster la charge et planifier l'entretien.":
        "فحص المكونات الأكثر إجهادا، وضبط الحمل، وجدولة الصيانة.",
}
GLOSS = {"surcharge": "حمل زائد", "usure": "تآكل", "outil": "الأداة", "surchauffe": "ارتفاع درجة الحرارة",
         "puissance": "القدرة", "couple": "عزم الدوران", "moteur": "المحرك", "vitesse": "السرعة",
         "température": "درجة الحرارة", "refroidissement": "التبريد", "inspection": "فحص",
         "contrôle": "فحص", "vérifier": "تحقق من", "remplacer": "استبدال", "immédiatement": "فورا"}
SHOTS = [("Usure avancée de l'outil de coupe.", "تآكل متقدم في أداة القطع."),
         ("Remplacer l'outil et vérifier le réglage de la machine.", "استبدال الأداة والتحقق من ضبط الآلة.")]
SYSTEM = ("You are a professional French-to-Arabic translator for industrial maintenance. Translate the user's "
          "text into Modern Standard Arabic. Output only the Arabic translation, in Arabic script, with no Latin, "
          "Cyrillic or Chinese characters. Keep feature names (tool_wear, torque, rpm, power, temp_diff, "
          "air_temp, process_temp), truck ids, numbers and units unchanged.")

def bad(s):
    s = ALLOW.sub(" ", s)
    return bool(re.search(r"[A-Za-z]{4,}", s) or re.search(r"[^\W\d_A-Za-z\u0600-\u06FF]", s))

def fix_words(s):
    return re.sub(r"[A-Za-zÀ-ÿ]{4,}", lambda m: GLOSS.get(m.group(0).lower(), m.group(0)), s)

def urgency_ar(fr):
    m = re.match(r"\s*([^-–—]+?)\s*[-–—]\s*(.+)$", fr)
    if not m:
        return None
    lvl, delay = m.group(1).strip().lower(), m.group(2).strip().lower()
    if lvl not in LEVEL_AR:
        return None
    if delay.startswith("imm"):
        d = "فورا"
    elif re.search(r"(\d+)\s*h", delay):
        d = f"خلال {re.search(r'(\d+)\s*h', delay).group(1)} ساعة"
    elif re.search(r"(\d+)\s*jour", delay):
        d = f"خلال {re.search(r'(\d+)\s*jour', delay).group(1)} أيام"
    else:
        return None
    return f"{LEVEL_AR[lvl]} - {d}"

def translate(text, temp):
    msgs = [{"role": "system", "content": SYSTEM}]
    for fr, ar in SHOTS:
        msgs += [{"role": "user", "content": fr}, {"role": "assistant", "content": ar}]
    msgs.append({"role": "user", "content": text})
    body = {"model": MODEL, "stream": False, "messages": msgs,
            "options": {"temperature": temp, "num_ctx": 4096, "num_predict": 300, "seed": int(temp * 100) + 7}}
    r = requests.post(HOST + "/api/chat", json=body, timeout=180)
    r.raise_for_status()
    return r.json()["message"]["content"].strip().strip('"«»')

memo = {}
def to_arabic(fr_text):
    if fr_text in MANUAL:
        return MANUAL[fr_text]
    if fr_text in memo:
        return memo[fr_text]
    for t in (0, 0.3, 0.6, 0.9, 1.0):
        try:
            out = fix_words(translate(fr_text, t))
        except Exception as e:
            print("  error", e)
            time.sleep(2)
            continue
        if out and not bad(out):
            memo[fr_text] = out
            return out
    memo[fr_text] = None
    return None

cache = json.loads(PATH.read_text(encoding="utf-8"))
fixed = still = 0
unresolved = set()
for key in sorted(k for k in cache if k.endswith("|ar")):
    ar, fr = cache[key], cache.get(key[:-2] + "fr")
    if not isinstance(ar, dict) or not isinstance(fr, dict):
        continue
    todo = [f for f in FIELDS if bad(str(ar.get(f, "")))]
    if not todo:
        continue
    if "urgency" in todo:
        u = urgency_ar(str(fr.get("urgency", "")))
        if u:
            ar["urgency"] = u
            todo.remove("urgency")
    for f in list(todo):
        res = to_arabic(str(fr.get(f, "")))
        if res:
            ar[f] = res
            todo.remove(f)
        else:
            unresolved.add(str(fr.get(f, "")))
    if todo:
        still += 1
        print("STILL BAD", key, todo)
    else:
        fixed += 1
        ar.pop("_ar_fallback", None)
        print("fixed", key)
    PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"done: fixed={fixed} still_bad={still}")
for s in sorted(unresolved):
    print("UNRESOLVED:", s)