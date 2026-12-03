"""Local checks, no API tokens. Run: python -X utf8 scripts\\verify_all.py"""
import ast, json, math, os, re, subprocess, sys
from pathlib import Path

os.environ["LLM_PROVIDER"] = "none"  # never call Ollama here
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import pandas as pd

OK = []
FIELDS = ("probable_cause", "recommended_action", "urgency")
LANGS = ("fr", "en", "ar")
BAD = re.compile(r"(?<![\w.])(None|nan|NaN)(?![\w])")

def rep(name, ok, info=""):
    OK.append(bool(ok))
    print(("PASS  " if ok else "FAIL  ") + name + (f"  |  {info}" if info else ""))

def run(name, fn):
    try:
        fn()
    except Exception as e:
        rep(name, False, f"{type(e).__name__}: {str(e)[:250]}")

pred = pd.read_csv("data/predictions.csv")
thr = json.load(open("models/threshold.json", encoding="utf-8"))["threshold"]
n = len(pred)
order = pred.sort_values("risk", ascending=False, kind="stable")
ncrit = math.ceil(n * 0.01)
crit = set(order.head(ncrit)["vehicle_id"])
def level(v, r):
    return "critical" if v in crit else "high" if r >= 0.5 else "medium" if r >= thr else "low"
LV = {v: level(v, r) for v, r in zip(pred["vehicle_id"], pred["risk"])}
print("levels:", pd.Series(LV).value_counts().to_dict(), "| threshold", round(thr, 4))
cache = json.load(open("data/explanations_cache.json", encoding="utf-8"))
trucks = sorted({k.split("|")[0] for k in cache})

def c_syntax():
    bad = []
    for p in [*ROOT.glob("*.py"), *(ROOT / "src").glob("*.py"), *(ROOT / "scripts").glob("*.py")]:
        try:
            ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as e:
            bad.append(f"{p.name}:{e.lineno}")
    rep("python files parse", not bad, ", ".join(bad))

def c_cache():
    miss = [f"{t}|{l}" for t in trucks for l in LANGS if f"{t}|{l}" not in cache]
    rep("cache complete (fr/en/ar for every truck)", not miss, f"{len(cache)} entries, {len(trucks)} trucks, missing {miss[:6]}")
    per = {k: 0 for k in ("critical", "high", "medium", "low")}
    for t in trucks:
        per[LV.get(t, "low")] += 1
    rep("cache has >=4 trucks per level", all(v >= 4 for v in per.values()), str(per))
    empty = [k for k, v in cache.items() if not isinstance(v, dict)
             or any(str(v.get(f, "")).strip() in ("", "None", "nan", "NaN") for f in FIELDS)]
    rep("no empty/None field in cache", not empty, str(empty[:6]))
    allow = r"(TRK-\d+|tool_wear|air_temp|process_temp|temp_diff|torque|power|rpm|shap|type)"
    # off = []
    # for k, v in cache.items():
    #     if k.endswith("|ar") and isinstance(v, dict):
    #         for f in FIELDS:
    #             w = re.findall(r"[A-Za-z]{4,}", re.sub(allow, " ", str(v.get(f, "")), flags=re.I))
    #             if w:
    #                 off.append(f"{k}.{f}:{w[:2]}")
    off = []
    for k, v in cache.items():
        if k.endswith("|ar") and isinstance(v, dict):
            for f in FIELDS:
                s = re.sub(allow, " ", str(v.get(f, "")), flags=re.I)
                if re.search(r"[A-Za-z]{4,}", s) or re.search(r"[^\W\d_A-Za-z\u0600-\u06FF]", s):
                    off.append(f"{k}.{f}")
    rep("Arabic entries have no stray Latin words", not off, str(off[:6]))

def c_backend():
    import backend
    df = backend.load_predictions()
    dr = [c for c in ("driver_1", "driver_2", "driver_3") if c in df.columns]
    bad = int(df[["risk"] + dr].isna().sum().sum()) + int(sum(df[c].astype(str).isin(["None", "nan", "NaN", ""]).sum() for c in dr))
    rep("load_predictions has no NaN/None", bad == 0, f"{len(df)} rows, {bad} bad cells")
    top = order.iloc[0]["vehicle_id"]
    for l in LANGS:
        e = backend.explain(top, l)
        ok = isinstance(e, dict) and all(str(e.get(f, "")).strip() not in ("", "None", "nan") for f in FIELDS)
        rep(f"explain({top},{l}) from cache", ok, "" if ok else str(e)[:150])
    unc = next(t for t in pred["vehicle_id"] if t not in trucks)
    r = backend.explain(unc, "fr")
    rep(f"uncached truck {unc}, no LLM: no crash", True, f"returned {type(r).__name__}")
    a = backend.ask_fleet("How many critical alerts?")
    rep("chat: critical count matches pandas", str(ncrit) in str(a), f"expected {ncrit} | {str(a)[:110]}")
    b = backend.ask_fleet("Which truck should I inspect first?")
    rep("chat: names the riskiest truck", str(top) in str(b), str(b)[:110])

def c_app():
    from streamlit.testing.v1 import AppTest
    from streamlit.testing.v1.element_tree import Block
    TXT = {"markdown", "html", "caption", "text", "metric", "alert", "error", "warning",
           "info", "success", "exception", "title", "header", "subheader", "code"}
    def scan(node, out):
        for ch in node.children.values():
            if isinstance(ch, Block):
                scan(ch, out)
                continue
            v = getattr(ch, "value", None)
            if isinstance(v, pd.DataFrame):
                out += v.astype(str).values.ravel().tolist()
            elif isinstance(v, (str, int, float)):
                out.append(str(v))
            if getattr(ch, "type", "") in TXT:
                out.append(str(getattr(ch, "proto", "")))
    def bad_of(at):
        out = []
        scan(at.main, out)
        scan(at.sidebar, out)
        return sorted({m.group(0) + " in: " + s[:70].replace("\n", " ") for s in out for m in [BAD.search(s)] if m})[:5]
    def pick(at, tid):
        for w in list(at.selectbox):
            for i, o in enumerate(str(x) for x in w.options):
                if re.search(re.escape(tid) + r"(?!\d)", o):
                    w.select_index(i)
                    return True
        return False
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
    rep("app loads, no exception", not at.exception, str([e.value for e in at.exception])[:250])
    b = bad_of(at)
    rep("first render: no None/nan", not b, str(b))
    unc = next(t for t in pred["vehicle_id"] if t not in trucks)
    for label, tid in (("cached top truck", order.iloc[0]["vehicle_id"]), ("uncached truck", unc)):
        if pick(at, tid):
            at.run()
            b = bad_of(at)
            rep(f"{label} {tid}: no exception, no None/nan", not at.exception and not b,
                str(b) or str([e.value for e in at.exception])[:200])
        else:
            print(f"SKIP  {label}: no selectbox lists {tid}")
    for w in list(at.radio) + list(at.selectbox):
        idx = next((i for i, o in enumerate(str(x) for x in w.options)
                    if "العربية" in o or o.strip().upper() in ("AR", "ARABIC")), None)
        if idx is not None:
            if hasattr(w, "select_index"):
                w.select_index(idx)
            else:
                w.set_value(list(w.options)[idx])
            at.run()
            b = bad_of(at)
            rep("Arabic UI: no exception, no None/nan", not at.exception and not b, str(b))
            break
    else:
        print("SKIP  language switch widget not found")

for name, fn in (("syntax", c_syntax), ("cache", c_cache), ("backend", c_backend), ("app", c_app)):
    run(name, fn)

s = subprocess.run(["git", "status", "--short"], capture_output=True, text=True).stdout.strip().splitlines()
print("git uncommitted files:", len(s), s[:8])
print(f"RESULT {sum(OK)}/{len(OK)} PASS")
print("MANUAL: download the work order PDF for the top truck in fr and ar and send them to me.")
sys.exit(0 if all(OK) else 1)