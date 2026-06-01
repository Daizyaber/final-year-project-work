"""CassaCare Flask Application – complete version."""
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import os, uuid
from dotenv import load_dotenv

# Load backend configuration
load_dotenv()

from utils.predictor import predict_image, get_disease_advice
from utils.db import (init_db, save_result, get_all_results, get_stats,
                      get_disease_distribution, save_outbreak_report,
                      save_subscription, get_outbreak_reports)

app = Flask(__name__)
app.secret_key = 'cassacare-muni-2025'
UPLOAD_FOLDER   = 'static/uploads'
ALLOWED_EXTS    = {'png','jpg','jpeg','gif','webp'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 10*1024*1024
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
init_db()

# ── data for static pages ─────────────────────────────────────────────────────
OFFICERS = [
    {'name':'Mr. David Opolot','title':'Senior Agricultural Officer',
     'area':'Arua City Central','phone':'+256 772 100 001',
     },
    {'name':'Ms. Grace Andiru','title':'Extension Officer – Crop Protection',
     'area':'Ayivu East Sub-county','phone':'+256 701 200 002',
     },
    {'name':'Mr. Emmanuel Drani','title':'NAADS Extension Officer',
     'area':'Vurra Sub-county','phone':'+256 782 300 003',
    
     },
    
]

OFFLINE_DISEASES = [
    {'name':'Cassava Mosaic Disease','code':'CMD','icon':'🍃','color':'#e65100',
     'cause':'Begomovirus transmitted by whitefly (Bemisia tabaci)',
     'symptoms':['Yellow/green mosaic mottling on leaves','Leaf distortion and curling',
                 'Chlorosis between leaf veins','Stunted plant growth'],
     'actions':['Remove and destroy infected plants','Never use as planting material',
                'Apply neem-based insecticide','Plant CMD-resistant variety']},
    {'name':'Cassava Brown Streak Disease','code':'CBSD','icon':'🟤','color':'#c62828',
     'cause':'Cassava brown streak viruses (CBSV/UCBSV), whitefly transmitted',
     'symptoms':['Yellow blotchy patches on leaves','Brown streaks on green stems',
                 'Internal brown rotting of roots','Necrotic leaf lesions'],
     'actions':['Uproot and burn infected plants','Do not eat discoloured roots',
                'Source certified CBSD-free cuttings','Report to extension officer']},
    {'name':'Cassava Bacterial Blight','code':'CBB','icon':'🦠','color':'#7b1fa2',
     'cause':'Xanthomonas axonopodis pv. manihotis (bacteria)',
     'symptoms':['Angular water-soaked leaf spots','Wilting of shoot tips',
                 'Gummy exudate on cut stems','Yellowing and leaf drop'],
     'actions':['Remove wilted shoots immediately','Disinfect tools with 10% bleach',
                'Improve field drainage','Apply copper-based bactericide']},
    {'name':'Cassava Green Mite','code':'CGM','icon':'🕷️','color':'#2e7d32',
     'cause':'Mononychellus tanajoa (mite pest)',
     'symptoms':['Yellowing of young leaves','Leaf distortion on new growth',
                 'Tiny mites visible under leaves','Reduced shoot growth'],
     'actions':['Apply acaricide (abamectin)','Remove heavily infested shoot tips',
                'Irrigate to raise humidity','Introduce predatory mites']},
    {'name':'Healthy Leaf','code':'OK','icon':'✅','color':'#2d7d46',
     'cause':'No disease detected',
     'symptoms':['Uniform dark green colour','Smooth leaf surface','Normal leaf shape',
                 'No spots, streaks or distortion'],
     'actions':['Continue current practices','Monitor weekly',
                'Use virus-free cuttings','Maintain whitefly control']},
]


def allowed_file(f):
    return '.' in f and f.rsplit('.',1)[1].lower() in ALLOWED_EXTS

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', stats=get_stats())

@app.route('/diagnose', methods=['GET','POST'])
def diagnose():
    if request.method == 'POST':
        if 'leaf_image' not in request.files:
            flash('No image uploaded.','error'); return redirect(request.url)
        file        = request.files['leaf_image']
        farmer_name = request.form.get('farmer_name','Anonymous')
        location    = request.form.get('location','Unknown')

        if file.filename == '':
            flash('No file selected.','error'); return redirect(request.url)
        if file and allowed_file(file.filename):
            ext      = file.filename.rsplit('.',1)[1].lower()
            filename = f"{uuid.uuid4().hex}.{ext}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # ── 1. Local ML Model — runs first to generate sensor data ────────
            local_result = predict_image(filepath)
            ml_probs     = local_result.get('all_probs', {})   # {'CMD': 72.1, ...}

            # ── 2. Gemini AI Agent — PRIMARY diagnostic authority ─────────────
            from utils.gemini_expert import run_gemini_agent
            agent = run_gemini_agent(filepath, ml_probs=ml_probs)

            if agent['success']:
                # ── 2a. Reject non-cassava images ─────────────────────────────
                if not agent['is_cassava'] or agent['label_short'] == 'INVALID':
                    try: os.remove(filepath)
                    except OSError: pass
                    return render_template('not_cassava.html',
                                           reason=agent['explanation'] or
                                                  'The AI agent determined this is not a cassava leaf.',
                                           farmer_name=farmer_name,
                                           location=location)

                # ── 2b. Build final result from Gemini's authoritative verdict ─
                from utils.predictor import CLASS_LABELS, CLASS_NAMES
                label_short = agent['label_short']
                label_idx   = CLASS_NAMES.index(label_short) if label_short in CLASS_NAMES else -1
                label_full  = CLASS_LABELS.get(label_idx, label_short) if label_idx >= 0 else label_short

                ml_agreed = (local_result.get('label_short') == label_short)

                # Confidence info banner
                conf = agent['confidence']
                if conf >= 82 and ml_agreed:
                    conf_info = {'level':'High',     'colour':'#2e7d32', 'icon':'✅',
                                 'message':'Gemini AI and local ML model both agree. Highly reliable result.'}
                elif conf >= 68:
                    conf_info = {'level':'Good',     'colour':'#558b2f', 'icon':'🟢',
                                 'message':'Gemini AI is confident in this result.'}
                elif conf >= 52:
                    conf_info = {'level':'Moderate', 'colour':'#f57f17', 'icon':'🟡',
                                 'message':'Result is likely correct — cross-check with visible symptoms.'}
                else:
                    conf_info = {'level':'Low',      'colour':'#c62828', 'icon':'🔴',
                                 'message':'Low confidence. Retake with better lighting or consult an officer.'}

                result = {
                    # Core identification
                    'not_cassava':        False,
                    'rejection_reason':   None,
                    'label':              label_full,
                    'label_short':        label_short,
                    'label_idx':          label_idx,

                    # Confidence & severity — Gemini is authoritative
                    'confidence':         agent['confidence'],
                    'confidence_info':    conf_info,
                    'low_confidence':     agent['confidence'] < 52,
                    'severity':           agent['severity'],
                    'severity_label':     agent['severity_label'],

                    # Gemini agent rich output
                    'gemini_verified':    True,
                    'gemini_explanation': agent['explanation'],
                    'gemini_evidence':    agent['visual_evidence'],
                    'gemini_ml_notes':    agent['ml_agreement'],
                    'gemini_urgency':     agent['urgency'],
                    'gemini_follow_up':   agent['follow_up'],
                    'gemini_match':       ml_agreed,

                    # Secondary: local ML context shown in UI
                    'model_used':         'Gemini AI Agent (primary) + SVM/DT Ensemble (sensor)',
                    'svm_dt_agreed':      local_result.get('svm_dt_agreed', False),
                    'all_probs':          ml_probs,
                    'features':           local_result.get('features', {}),
                }

            else:
                # ── 2c. Gemini failed — fall back gracefully to local ML ───────
                print(f"[App] ⚠️  Gemini agent failed: {agent.get('error')} — using local ML fallback.")

                # Reject non-cassava at local gate if Gemini is unavailable
                if local_result.get('not_cassava'):
                    try: os.remove(filepath)
                    except OSError: pass
                    return render_template('not_cassava.html',
                                           reason=local_result['rejection_reason'],
                                           farmer_name=farmer_name,
                                           location=location)

                result = local_result
                result['gemini_verified']    = False
                result['gemini_explanation'] = f'Gemini AI unavailable: {agent.get("error", "Unknown error")}'
                result['gemini_urgency']     = 'N/A'
                result['gemini_follow_up']   = ''

            # ── 3. Save and render ────────────────────────────────────────────
            advice = get_disease_advice(result['label_short'], result['severity'])
            save_result(farmer_name, location, filename, result, advice)

            return render_template('result.html', result=result, advice=advice,
                                   image_path=filename, farmer_name=farmer_name,
                                   location=location)
        flash('Invalid file type.','error'); return redirect(request.url)
    return render_template('diagnose.html')
      
@app.route('/history')
def history():
    return render_template('history.html', results=get_all_results())

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html', stats=get_stats(),
                           results=get_all_results(limit=10),
                           disease_dist=get_disease_distribution())

@app.route('/extension', methods=['GET'])
def extension():
    return render_template('extension.html', officers=OFFICERS)

@app.route('/extension/report', methods=['POST'])
def report_outbreak():
    save_outbreak_report(
        request.form.get('farmer_name',''),
        request.form.get('location',''),
        request.form.get('disease',''),
        request.form.get('area_affected',''),
        request.form.get('description','')
    )
    flash('✅ Outbreak report submitted. An extension officer will contact you soon.','success')
    return redirect(url_for('extension'))


@app.route('/offline')
def offline():
    return render_template('offline.html', diseases=OFFLINE_DISEASES)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/api/stats')
def api_stats():
    return jsonify(get_stats())


if __name__ == '__main__':
    app.run(debug=True, port=5000)
