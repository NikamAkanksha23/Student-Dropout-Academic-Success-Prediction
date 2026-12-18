"""
Logistic Regression Prediction App
- Single prediction with probability gauge + feature-impact breakdown
- Batch prediction via CSV upload (+ downloadable results)
- JSON API (/api/predict), health check (/health), prediction history
Run locally :  python app.py
Production  :  gunicorn app:app
"""
import io
import os
import pickle
from collections import deque
from datetime import datetime

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request, send_file

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, os.environ.get("MODEL_FILE", "logistic.pkl"))

# Rename these to match what class 0 / class 1 mean in YOUR model
LABELS = {0: os.environ.get("LABEL_0", "Low Risk"), 1: os.environ.get("LABEL_1", "High Risk")}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = list(getattr(model, "feature_names_in_", []))
COEF = model.coef_[0]
INTERCEPT = float(model.intercept_[0])
HISTORY = deque(maxlen=10)

# UI metadata: label, default value, step, hint (edit freely)
META = {  # name: (label, default, step, hint, group, min, max)
    "scholarship": ("Scholarship", 0, 1, "Scholarship value / flag", 0, 0, 1),
    "high_school_gpa": ("High School GPA", 3.0, 0.01, "Previous academic score", 0, 0, 4),
    "admission_score": ("Admission Score", 70, 0.1, "Entrance / admission score", 0, 0, 100),
    "attendance_pct": ("Attendance %", 85, 0.1, "Class attendance percentage", 1, 0, 100),
    "study_hours_week": ("Study Hours / Week", 15, 0.5, "Weekly self-study hours", 1, 0, 60),
    "part_time_job_hours": ("Part-time Job Hours", 5, 0.5, "Weekly work hours", 1, 0, 40),
    "lms_logins_week": ("LMS Logins / Week", 10, 1, "Learning platform logins", 1, 0, 40),
    "stress_index": ("Stress Index", 5, 0.1, "Self-reported stress level", 1, 0, 10),
    "sem1_gpa": ("Semester 1 GPA", 3.0, 0.01, "GPA in semester 1", 2, 0, 4),
    "sem1_credits_passed_pct": ("Sem 1 Credits Passed %", 90, 0.1, "Share of credits passed", 2, 0, 100),
    "sem2_gpa": ("Semester 2 GPA", 3.0, 0.01, "GPA in semester 2", 2, 0, 4),
    "final_gpa": ("Final GPA", 3.0, 0.01, "Latest cumulative GPA", 2, 0, 4),
}
GROUPS = ["🎓 Admission & Background", "📚 Engagement & Lifestyle", "📈 Academic Performance"]


def feature_meta():
    out = []
    for name in FEATURES:
        label, default, step, hint, grp, lo, hi = META.get(
            name, (name.replace("_", " ").title(), 0, 0.01, "", 0, 0, 100)
        )
        out.append({"name": name, "label": label, "default": default, "step": step,
                    "hint": hint, "group": grp, "min": lo, "max": hi})
    return out


def grouped_meta():
    items = feature_meta()
    return [(g, [i for i in items if i["group"] == n]) for n, g in enumerate(GROUPS)
            if any(i["group"] == n for i in items)]


def predict_frame(df: pd.DataFrame):
    X = df[FEATURES].astype(float)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return pred, proba


def explain(values: dict, top_n=6):
    """Contribution of each feature to the log-odds (coef * value)."""
    contribs = [
        {"feature": f, "label": META.get(f, (f,))[0], "impact": float(c * values[f])}
        for f, c in zip(FEATURES, COEF)
    ]
    contribs.sort(key=lambda d: abs(d["impact"]), reverse=True)
    return contribs[:top_n]


def parse_input(data: dict):
    missing = [f for f in FEATURES if f not in data or str(data[f]).strip() == ""]
    if missing:
        raise ValueError(f"Missing fields: {', '.join(missing)}")
    try:
        return {f: float(data[f]) for f in FEATURES}
    except (TypeError, ValueError):
        raise ValueError("All inputs must be valid numbers.")


def run_single(values: dict):
    df = pd.DataFrame([values])
    pred, proba = predict_frame(df)
    p = float(proba[0])
    result = {
        "prediction": int(pred[0]),
        "label": LABELS[int(pred[0])],
        "probability": round(p, 4),
        "confidence": round(max(p, 1 - p), 4),
        "drivers": explain(values),
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }
    HISTORY.appendleft({"label": result["label"], "probability": result["probability"],
                        "time": result["timestamp"]})
    return result


@app.route("/")
def index():
    return render_template_string(PAGE, groups=grouped_meta(), labels=LABELS)


@app.route("/predict", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(silent=True) or request.form.to_dict()
        return jsonify({"ok": True, **run_single(parse_input(payload)),
                        "history": list(HISTORY)})
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:  # noqa
        return jsonify({"ok": False, "error": f"Server error: {e}"}), 500


@app.route("/batch", methods=["POST"])
def batch():
    file = request.files.get("file")
    if not file or not file.filename.lower().endswith(".csv"):
        return jsonify({"ok": False, "error": "Please upload a .csv file."}), 400
    try:
        df = pd.read_csv(file)
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            return jsonify({"ok": False, "error": f"CSV missing columns: {', '.join(missing)}"}), 400
        pred, proba = predict_frame(df)
        df["prediction"] = [LABELS[int(p)] for p in pred]
        df["probability"] = np.round(proba, 4)
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        buf.seek(0)
        return send_file(io.BytesIO(buf.getvalue().encode()), mimetype="text/csv",
                         as_attachment=True, download_name="predictions.csv")
    except Exception as e:  # noqa
        return jsonify({"ok": False, "error": f"Could not process file: {e}"}), 400


@app.route("/template.csv")
def template_csv():
    row = {m["name"]: m["default"] for m in feature_meta()}
    buf = io.BytesIO(pd.DataFrame([row]).to_csv(index=False).encode())
    return send_file(buf, mimetype="text/csv", as_attachment=True, download_name="template.csv")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": type(model).__name__, "features": len(FEATURES)})


PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Student Risk Predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{--bg:#0b0d1f;--card:rgba(255,255,255,.06);--bd:rgba(255,255,255,.1);--tx:#f1f2ff;--mut:#9ea3cc;--a:#8b5cf6;--b:#22d3ee;--ok:#34d399;--mid:#fbbf24;--bad:#fb7185;--inp:rgba(255,255,255,.06)}
body.light{--bg:#f4f5ff;--card:#ffffff;--bd:#e4e6f7;--tx:#1a1c3a;--mut:#6a6f95;--inp:#f1f2fb}
*{box-sizing:border-box}
body{margin:0;font-family:'Plus Jakarta Sans',system-ui,sans-serif;color:var(--tx);background:var(--bg);min-height:100vh;
padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
body:before{content:"";position:fixed;inset:0;z-index:-1;background:radial-gradient(700px 400px at 8% -5%,#8b5cf644,transparent),radial-gradient(600px 400px at 95% 5%,#22d3ee33,transparent),radial-gradient(500px 400px at 50% 110%,#fb718522,transparent)}
.wrap{max-width:1180px;margin:auto;padding:22px 18px 60px}
nav{display:flex;justify-content:space-between;align-items:center}
.logo{display:flex;align-items:center;gap:10px;font-weight:800;font-size:1.1rem}
.logo i{font-style:normal;display:grid;place-items:center;width:38px;height:38px;border-radius:12px;background:linear-gradient(135deg,var(--a),var(--b))}
.hero{text-align:center;margin:34px 0 26px}
.hero h1{margin:0;font-size:clamp(1.9rem,4.5vw,3rem);font-weight:800;line-height:1.1}
.hero h1 span{background:linear-gradient(90deg,var(--a),var(--b));-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{color:var(--mut);max-width:560px;margin:12px auto 18px}
.chips{display:flex;gap:10px;justify-content:center;flex-wrap:wrap}
.chip,.btn{font-family:inherit;cursor:pointer;border-radius:999px;border:1px solid var(--bd);background:var(--card);color:var(--tx);padding:9px 18px;font-weight:600;font-size:.85rem;transition:.2s}
.chip:hover{border-color:var(--a);transform:translateY(-2px)}
.btn.main{background:linear-gradient(90deg,var(--a),var(--b));border:0;color:#fff;border-radius:12px;padding:12px 22px}
.btn.main:hover{box-shadow:0 10px 28px #8b5cf655;transform:translateY(-2px)}
.grid{display:grid;grid-template-columns:1.35fr 1fr;gap:20px;align-items:start}
@media(max-width:920px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--bd);border-radius:20px;padding:22px;backdrop-filter:blur(16px);margin-bottom:18px}
.card h2{margin:0 0 4px;font-size:1.02rem;font-weight:700}
.card .hint{color:var(--mut);font-size:.8rem;margin-bottom:14px}
.fields{display:grid;grid-template-columns:repeat(2,1fr);gap:16px 20px}
@media(max-width:560px){.fields{grid-template-columns:1fr}}
.f label{display:flex;justify-content:space-between;font-size:.78rem;color:var(--mut);margin-bottom:6px;font-weight:600}
.row{display:flex;gap:10px;align-items:center}
input[type=number]{width:78px;padding:8px 8px;border-radius:10px;border:1px solid var(--bd);background:var(--inp);color:var(--tx);font:inherit;font-size:.85rem;text-align:center}
input[type=range]{flex:1;accent-color:var(--a);height:5px}
input:focus{outline:2px solid var(--a)}
.sticky{position:sticky;top:14px}
.gauge{position:relative;width:260px;margin:6px auto 0}
.gauge .v{position:absolute;left:0;right:0;bottom:2px;text-align:center}
.gauge .v b{font-size:2.5rem;font-weight:800;display:block;line-height:1}
.gauge .v span{font-size:.75rem;color:var(--mut)}
.badge{display:inline-block;padding:7px 18px;border-radius:999px;font-weight:700;margin:14px 0 4px;font-size:.9rem}
.center{text-align:center}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:14px}
.stat{background:var(--inp);border-radius:14px;padding:12px}
.stat small{color:var(--mut);display:block;font-size:.7rem}.stat b{font-size:1.1rem}
.ins{display:flex;gap:10px;padding:10px 0;border-bottom:1px solid var(--bd);font-size:.85rem}
.ins:last-child{border:0}
.bar{display:flex;align-items:center;gap:8px;margin:9px 0;font-size:.78rem}
.bar .n{width:128px;color:var(--mut)}.bar .t{flex:1;height:8px;background:var(--bd);border-radius:6px;position:relative}
.bar .f2{position:absolute;height:100%;border-radius:6px;transition:.5s}.bar b{width:42px;text-align:right}
.hist{display:flex;justify-content:space-between;font-size:.82rem;padding:8px 0;border-bottom:1px solid var(--bd)}
.err{background:#fb718522;color:var(--bad);padding:10px 14px;border-radius:10px;margin-top:12px;display:none;font-size:.85rem}
.drop{border:2px dashed var(--bd);border-radius:16px;padding:20px;text-align:center;color:var(--mut)}
.dim{opacity:.55}
</style>
</head>
<body>
<div class="wrap">
<nav><div class="logo"><i>🎓</i>RiskLens</div>
<button class="chip" onclick="document.body.classList.toggle('light')">🌓 Theme</button></nav>

<section class="hero">
  <h1>Predict student outcomes <span>instantly</span></h1>
  <p>Adjust the sliders and watch the logistic regression model update the risk score, key drivers and advice in real time.</p>
  <div class="chips">
    <button class="chip" onclick="preset('strong')">🌟 Strong student</button>
    <button class="chip" onclick="preset('avg')">📘 Average student</button>
    <button class="chip" onclick="preset('risk')">⚠️ Struggling student</button>
  </div>
</section>

<div class="grid">
 <div>
  <form id="f" onsubmit="return false">
  {% for g, items in groups %}
  <div class="card"><h2>{{ g }}</h2><div class="hint">Drag the slider or type a value</div>
   <div class="fields">
   {% for f in items %}
    <div class="f"><label><span>{{ f.label }}</span></label>
     <div class="row"><input type="range" min="{{ f.min }}" max="{{ f.max }}" step="{{ f.step }}" value="{{ f.default }}" data-for="{{ f.name }}">
     <input type="number" name="{{ f.name }}" value="{{ f.default }}" step="{{ f.step }}" title="{{ f.hint }}"></div></div>
   {% endfor %}
   </div></div>
  {% endfor %}
  </form>
  <div class="card"><h2>📂 Batch prediction</h2><div class="hint">Upload a CSV with the same 12 columns</div>
   <div class="drop"><input type="file" id="csv" accept=".csv"><br><br>
   <button class="btn main" onclick="batch()">Upload &amp; download results</button>
   <button class="chip" onclick="tmpl()">Get template</button></div>
   <div class="err" id="err2"></div></div>
 </div>

 <div class="sticky">
  <div class="card center" id="res"><h2>Risk score</h2>
   <div class="gauge">
    <svg viewBox="0 0 200 115" width="260"><defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="#34d399"/><stop offset=".5" stop-color="#fbbf24"/><stop offset="1" stop-color="#fb7185"/></linearGradient></defs>
    <path d="M20 100 A80 80 0 0 1 180 100" stroke="var(--bd)" stroke-width="16" fill="none" stroke-linecap="round"/>
    <path id="arc" d="M20 100 A80 80 0 0 1 180 100" stroke="url(#g)" stroke-width="16" fill="none" stroke-linecap="round" stroke-dasharray="251.3" stroke-dashoffset="251.3" style="transition:stroke-dashoffset .8s cubic-bezier(.3,1,.4,1)"/></svg>
    <div class="v"><b id="pct">–</b><span>probability of class 1</span></div></div>
   <div class="badge" id="badge">Waiting…</div>
   <div class="stats"><div class="stat"><small>Prediction</small><b id="pred">–</b></div><div class="stat"><small>Confidence</small><b id="conf">–</b></div></div>
   <div class="err" id="err"></div></div>
  <div class="card"><h2>💡 Insights</h2><div class="hint">What is moving this prediction</div><div id="ins" class="dim">Adjust any value to begin</div></div>
  <div class="card"><h2>📊 Top drivers</h2><div class="hint">Red pushes toward class 1, green toward class 0</div><div id="drv"></div></div>
  <div class="card"><h2>🕘 Recent predictions</h2><div id="hist" class="dim">No history yet</div></div>
 </div>
</div>
</div>

<script>
const form=document.getElementById('f'),PRESETS={
 strong:{scholarship:1,high_school_gpa:3.8,admission_score:90,attendance_pct:95,study_hours_week:25,part_time_job_hours:0,lms_logins_week:20,stress_index:3,sem1_gpa:3.8,sem1_credits_passed_pct:100,sem2_gpa:3.8,final_gpa:3.8},
 risk:{scholarship:0,high_school_gpa:2.0,admission_score:55,attendance_pct:60,study_hours_week:5,part_time_job_hours:20,lms_logins_week:3,stress_index:8,sem1_gpa:1.8,sem1_credits_passed_pct:50,sem2_gpa:1.6,final_gpa:1.7}};
const DEF=Object.fromEntries(new FormData(form));PRESETS.avg=DEF;
const err=m=>{const e=document.getElementById('err');e.textContent=m;e.style.display=m?'block':'none'};
function setVals(v){for(const k in v){form.elements[k].value=v[k];const r=form.querySelector('[data-for="'+k+'"]');if(r)r.value=v[k]}run()}
function preset(n){setVals(PRESETS[n])}
form.addEventListener('input',e=>{const t=e.target;
  if(t.dataset.for){form.elements[t.dataset.for].value=t.value}
  else if(t.name){const r=form.querySelector('[data-for="'+t.name+'"]');if(r)r.value=t.value}
  clearTimeout(window._t);window._t=setTimeout(run,200)});
async function callModel(v){
  const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(v)});
  return r.json();
}
async function run(){
  err('');
  for(const el of form.querySelectorAll('input[type=number]'))if(el.value===''||isNaN(el.value)){return}
  try{const d=await callModel(Object.fromEntries(new FormData(form)));
    if(!d.ok){err(d.error);return}show(d)}catch(e){err('Network error. Please try again.')}
}
function show(d){
  const p=d.probability,bad=d.prediction===1,col=p<.3?'var(--ok)':p<.6?'var(--mid)':'var(--bad)';
  document.getElementById('arc').style.strokeDashoffset=251.3*(1-p);
  document.getElementById('pct').textContent=Math.round(p*100)+'%';
  const lvl=p<.3?'Low':p<.6?'Moderate':'High';
  const b=document.getElementById('badge');b.textContent=d.label+' · '+lvl+' likelihood';b.style.background=col+'22';b.style.color=col;
  document.getElementById('pred').textContent=d.label;
  document.getElementById('conf').textContent=(d.confidence*100).toFixed(1)+'%';
  const top=d.drivers.slice(0,3),i=document.getElementById('ins');i.className='';
  i.innerHTML=top.map(x=>{const up=x.impact>0;return '<div class="ins"><span>'+(up?'🔺':'🟢')+'</span><span><b>'+x.label+'</b> is '+(up?'raising':'lowering')+' the class-1 probability ('+(up?'+':'')+x.impact.toFixed(2)+').</span></div>'}).join('');
  const mx=Math.max(...d.drivers.map(x=>Math.abs(x.impact)),1e-9);
  document.getElementById('drv').innerHTML=d.drivers.map(x=>{const w=Math.abs(x.impact)/mx*50,pos=x.impact>=0;
    return '<div class="bar"><div class="n">'+x.label+'</div><div class="t"><div class="f2" style="width:'+w+'%;'+(pos?'left:50%;background:var(--bad)':'right:50%;background:var(--ok)')+'"></div></div><b>'+(pos?'+':'')+x.impact.toFixed(2)+'</b></div>'}).join('');
  const h=document.getElementById('hist');h.className='';
  h.innerHTML=d.history.map(x=>'<div class="hist"><span>'+x.time+'</span><span>'+x.label+'</span><b>'+(x.probability*100).toFixed(1)+'%</b></div>').join('');
}
async function batch(){
  const e=document.getElementById('err2');e.style.display='none';
  const f=document.getElementById('csv').files[0];
  if(!f){e.textContent='Choose a CSV file first.';e.style.display='block';return}
  const fd=new FormData();fd.append('file',f);
  const r=await fetch('/batch',{method:'POST',body:fd});
  if(!r.ok){const d=await r.json();e.textContent=d.error;e.style.display='block';return}
  const a=document.createElement('a');a.href=URL.createObjectURL(await r.blob());a.download='predictions.csv';a.click();
}
function tmpl(){window.location='/template.csv'}
run();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
