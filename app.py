import zipfile
import os
import json
import re
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from difflib import SequenceMatcher

# --- CONFIGURATION ET EXTRACTION ---
root_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(root_dir, "model_files")

if not os.path.isdir(model_dir):
    alt_model_dir = root_dir
    if os.path.exists(os.path.join(alt_model_dir, "model.safetensors")):
        model_dir = alt_model_dir
    else:
        raise FileNotFoundError(
            f"Model directory not found. Please place the model in '{model_dir}' or add the necessary files to the project root."
        )

app = Flask(__name__)
CORS(app)

# --- LOAD MODEL ---
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForTokenClassification.from_pretrained(model_dir)
ner = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

# --- LOAD KB ---
try:
    with open("knowledge_base_v5.json", "r", encoding="utf-8") as f:
        kb = json.load(f)
except FileNotFoundError:
    print("Erreur : Le fichier knowledge_base_v5.json est introuvable !")
    kb = {}

# --- CLEAN ---
STOP_WORDS = {
    'te3','ta3','de','du','le','la','f','fi','rohna','zorna','mchit',
    'l','el','al','w','wa','en','dans','nchoufou','tfarna','dyal','dial',
    'شفنا','ديال','visitina','zorna','chfna','wslna','seftna','les',
}

def nettoyer(text):
    if not text: return ""
    text = text.lower()
    return re.sub(r"[^\w\s]", "", text).strip()


def nettoyer_darija(t):
    if not t: return ""
    t = t.lower()
    t = re.sub(r"\b[ld]['']?", " ", t)
    t = re.sub(r"[^\w\s\u0600-\u06FF]", " ", t)
    return " ".join(word for word in t.split() if word not in STOP_WORDS and len(word) > 1)


def chercher_lieu_fuzzy(phrase, kb, seuil=0.35):
    phrase_brute = phrase.lower()

    mots_periode = {
        'romain': ['romain', 'timgad', 'tipaza', 'djemila'],
        'ottoman': ['ottoman', 'turc', 'قصبة', 'casbah'],
        'colonial français': ['colonial', 'français'],
        'islamique': ['mosquée', 'mosquee', 'جامع', 'مسجد', 'zaouia'],
        'naturelle': ['montagne', 'plage', 'forêt', 'parc', 'chute'],
    }
    periode_detectee = next(
        (p for p, mots in mots_periode.items() if any(m in phrase_brute for m in mots)),
        None
    )

    toutes_wilayas = set(str(info.get('wilaya', '')).lower() for info in kb.values())
    wilaya_detectee = next((w for w in toutes_wilayas if w and w in phrase_brute), None)

    phrase_sans_wilaya = phrase_brute
    if wilaya_detectee:
        phrase_sans_wilaya = phrase_brute.replace(wilaya_detectee, "").strip()

    phrase_c = nettoyer_darija(phrase_sans_wilaya if len(phrase_sans_wilaya) > 2 else phrase_brute)

    resultats = []
    for var, infos in kb.items():
        nom_p = str(infos.get('nom_propre', '')).lower()
        wilaya_p = str(infos.get('wilaya', '')).lower()

        var_c = nettoyer_darija(var)
        score = SequenceMatcher(None, phrase_c, var_c).ratio()

        if wilaya_detectee:
            if wilaya_p == wilaya_detectee:
                score += 0.45
                if nom_p != wilaya_p:
                    score += 0.15
            else:
                score -= 0.8

        if infos.get('id_wikidata'):
            score += 0.05
        if periode_detectee and infos.get('periode') == periode_detectee:
            score += 0.1

        resultats.append({**infos, 'score': score})

    res_sorted = sorted([r for r in resultats if r['score'] >= seuil], key=lambda x: x['score'], reverse=True)
    return res_sorted[0] if res_sorted else None


def chercher_multi_choix(phrase, kb, type_filter=None, max_results=5):
    phrase_c = phrase.lower()
    types_cles = {
        'plage': ['plage', 'b7ar', 'bhar', 'شاطئ', 'beach', 'mer'],
        'mosquée': ['mosquée', 'mosquee', 'جامع', 'مسجد', 'mosque', 'zaouia'],
        'ruines': ['ruines', 'ruine', 'آثار', 'timgad', 'djemila', 'romain'],
        'pont': ['pont', 'ponts', 'lpont', 'lponts', 'جسر', 'جسور', 'قنطرة', 'قناطر', 'bridge'],
        'musée': ['musée', 'musee', 'متحف', 'museum'],
        'monument': ['maqam', 'ma9am', 'مقام', 'monument'],
        'montagne': ['montagne', 'جبل', 'pic', 'sommet', 'col'],
        'parc': ['parc', 'jardin', 'حديقة', 'forêt', 'réserve'],
        'site archéologique': ['archeologique', 'romain', 'numide', 'phénicien', 'préhistorique'],
        'casbah': ['casbah', 'kasbah', 'lcasbah', 'lkasbah', 'القصبة', 'قصبة', 'alcazaba'],
    }

    phrase_clean = re.sub(r"[^\w\s\u0600-\u06FF]", " ", phrase_c)
    wilayas_dz = {v['wilaya'].lower() for v in kb.values() if v.get('wilaya')}
    wilaya_det = next((w for w in wilayas_dz if w and w in phrase_clean), None)

    type_det = None
    if type_filter:
        candidate = type_filter.lower().strip()
        if candidate in types_cles:
            type_det = candidate
        else:
            for k, syns in types_cles.items():
                if candidate == k or candidate in syns:
                    type_det = k
                    break

    if not type_det:
        for k, syns in types_cles.items():
            if any(re.search(rf"\b{re.escape(s)}\b", phrase_clean) for s in syns):
                type_det = k
                break

    if not type_det:
        return None

    all_res = []
    syns_list = types_cles.get(type_det, [])

    for infos in kb.values():
        target_str = f"{infos.get('type','')} {infos.get('nom_propre','')} {infos.get('wilaya','')}".lower()

        if wilaya_det and wilaya_det != str(infos.get('wilaya','')).lower():
            continue

        if type_filter:
            if type_det not in str(infos.get('type','')).lower() and not any(re.search(rf"\b{re.escape(s)}\b", target_str) for s in syns_list):
                continue
        else:
            if not any(re.search(rf"\b{re.escape(s)}\b", target_str) for s in syns_list):
                continue

        all_res.append(infos)

    if not all_res:
        return None

    unique_res = list({r['nom_propre']: r for r in all_res}.values())
    unique_res.sort(key=lambda x: (bool(x.get('id_wikidata')), x.get('nom_propre')), reverse=True)
    return unique_res[:max_results]


# --- FUZZY MATCHING ---
def match_lieu(text):
    text_clean = nettoyer(text)
    best_match = None
    best_score = 0

    for k, v in kb.items():
        score = SequenceMatcher(None, text_clean, nettoyer(k)).ratio()
        if score > best_score:
            best_score = score
            best_match = v

    if best_score < 0.6:
        for k, v in kb.items():
            nom_propre = nettoyer(v.get("nom_propre", ""))
            score = SequenceMatcher(None, text_clean, nom_propre).ratio()
            if score > 0.8:
                return v

    return best_match if best_score > 0.4 else None


# --- Helper: sérialise un item KB en dict résultat ---
def serialize_place(item, extracted=None):
    """Extrait les champs utiles d'un item KB, y compris 'periode'."""
    return {
        "name":        item.get("nom_propre"),
        "wilaya":      item.get("wilaya"),
        "type":        item.get("type"),
        "periode":     item.get("periode") or item.get("period") or None,  # robuste aux deux clés
        "id_wikidata": item.get("id_wikidata"),
        "extracted":   extracted,
    }


# --- API ---
@app.route("/", methods=["GET"])
def index():
    return send_from_directory(root_dir, 'index.html')

@app.route("/<path:path>", methods=["GET"])
def static_files(path):
    return send_from_directory(root_dir, path)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json or {}
    text = str(data.get("text", "")).strip()
    type_filter = data.get("type_filter")
    try:
        max_results = int(data.get("max_results", 1))
    except (TypeError, ValueError):
        max_results = 1

    if not text:
        return jsonify({"success": False, "error": "Texte vide"}), 400

    multi = chercher_multi_choix(text, kb, type_filter=type_filter, max_results=max_results)
    if multi and len(multi) > 1:
        results = [serialize_place(item, extracted=text) for item in multi]
        return jsonify({
            "success": True,
            "mode": "multi",
            "count": len(results),
            "results": results,
            "extracted": text,
        })

    preds = ner(text)
    loc = text
    if preds:
        extracted_words = [p['word'] for p in preds]
        loc = "".join([w.replace("##", "") if w.startswith("##") else " " + w for w in extracted_words]).strip()

    match = match_lieu(loc)
    if not match:
        match = chercher_lieu_fuzzy(text, kb)

    if match:
        return jsonify({
            "success": True,
            "mode": "single",
            "result": serialize_place(match, extracted=loc),
        })

    return jsonify({"success": False, "error": "Lieu non trouvé", "extracted": loc})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
