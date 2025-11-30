import re
import json
import pickle
from flask import Flask, request, jsonify, Response
from functools import lru_cache
import spacy
from langdetect import detect
from flask_cors import CORS
import time  # pour mesurer le temps de recherche



# -----------------------------
# CONFIGURATION
# -----------------------------
CACHE_FILE = "graph_cache_multilang.pkl"
INDEX_FILE = "inverted_index_multilang.pkl"

app = Flask(__name__)
CORS(app)  # permet à  frontend d'accéder à l'API
# -----------------------------
# CHARGEMENT DES DONNÉES EN MÉMOIRE
# -----------------------------
print(" Chargement des fichiers de cache...")

with open(CACHE_FILE, "rb") as f:
    cache_data = pickle.load(f)
pagerank_scores = cache_data.get("pagerank_scores", {})
graph = cache_data.get("graph", {})

with open(INDEX_FILE, "rb") as f:
    index_data = pickle.load(f)

word_to_books = index_data.get("word_to_books", {})
word_counts = index_data.get("word_counts", {})
book_titles = index_data.get("book_titles", {})

print(" Données chargées avec succès.")

# -----------------------------
# CHARGEMENT DES MODELES SPACY
# -----------------------------
SPACY_MODELS = {
    'en': spacy.load("en_core_web_sm", disable=["parser", "ner"]),
    'fr': spacy.load("fr_core_news_sm", disable=["parser", "ner"]),
    'es': spacy.load("es_core_news_sm", disable=["parser", "ner"]),
    'de': spacy.load("de_core_news_sm", disable=["parser", "ner"]),
    'it': spacy.load("it_core_news_sm", disable=["parser", "ner"]),
    'pt': spacy.load("pt_core_news_sm", disable=["parser", "ner"]),
    'nl': spacy.load("nl_core_news_sm", disable=["parser", "ner"]),
}

# -----------------------------
# UTILITAIRES
# -----------------------------
def detect_language(word):
    """Détecte la langue d’un mot, par défaut anglais."""
    try:
        lang = detect(word)
        if lang in SPACY_MODELS:
            return lang
    except:
        pass
    return 'en'

def lemmatize_keyword(keyword):
    """Renvoie le lemme racine du mot clé dans sa langue détectée."""
    lang = detect_language(keyword)
    nlp = SPACY_MODELS.get(lang, SPACY_MODELS['en'])
    doc = nlp(keyword.lower().strip())
    if len(doc) > 0:
        lemma = doc[0].lemma_.lower()
        print(f" Lemmatization: '{keyword}' ({lang}) → '{lemma}'")
        return lemma
    return keyword.lower()

def get_jaccard(book_id):
    """Retourne le score Jaccard moyen pour un livre donné."""
    if book_id in graph:
        neighbors = graph[book_id]
        return sum(d['weight'] for d in neighbors.values()) / len(neighbors) if neighbors else 0
    return 0

def neighbors_func(book_id, top_n=2, exclude_titles=None):
    """Retourne les titres les plus proches selon le graphe Jaccard."""
    if exclude_titles is None:
        exclude_titles = set()
    if book_id not in graph:
        return []
    sorted_neighbors = sorted(graph[book_id].items(), key=lambda x: x[1]['weight'], reverse=True)
    top_neighbors = []
    for n_id, attr in sorted_neighbors:
        title = book_titles.get(n_id)
        if title and title not in exclude_titles:
            top_neighbors.append(title)
        if len(top_neighbors) >= top_n:
            break
    return top_neighbors

# -----------------------------
# CACHE POUR RECHERCHES
# -----------------------------
@lru_cache(maxsize=5000)
def search_books(keyword):
    """Retourne les IDs de livres contenant un mot (index inversé)"""
    keyword = keyword.lower().strip()
    return word_to_books.get(keyword, set())

# -----------------------------
# ROUTES
# -----------------------------
@app.route('/')
def home():
    return jsonify({"message": "Bienvenue dans notre Site de Recherche."})

# --- Recherche simple (mot exact ou dérivé) ---
@app.route('/search')
def search_endpoint():
    start_time = time.time()  # démarrage chronomètre
    keyword = request.args.get('keyword', '').strip()
    sort_by = request.args.get('sort_by', 'count').lower()

    if not keyword:
        return jsonify({"error": "Paramètre 'keyword' requis"}), 400

 
    book_ids = search_books(keyword.lower())  # directement le mot en minuscule

    results = []
    for book_id in book_ids:
        title = book_titles.get(book_id, "Inconnu")
        count = word_counts.get(keyword.lower(), {}).get(book_id, 0)

        if count > 0:
            results.append({
                "title": title,
                "occurrences": count,
                "pagerank_score": pagerank_scores.get(book_id, 0),
                "jaccard_score": get_jaccard(book_id),
                "Titres similaires": neighbors_func(book_id, top_n=2, exclude_titles={title})
            })

    # Tri
    if sort_by == 'count':
        results.sort(key=lambda x: x['occurrences'], reverse=True)
    elif sort_by == 'pagerank':
        results.sort(key=lambda x: x['pagerank_score'], reverse=True)
    elif sort_by == 'jaccard':
        results.sort(key=lambda x: x['jaccard_score'], reverse=True)
    else:
        return jsonify({"error": "sort_by doit être 'count', 'pagerank' ou 'jaccard'"}), 400
    end_time = time.time()
    time_seconds = round(end_time - start_time, 4)
    return Response(
        json.dumps({
            "keyword": keyword,
            "sort_by": sort_by,
            "results": results,
            "time_seconds": time_seconds

        }, indent=2, ensure_ascii=False),
        content_type="application/json; charset=utf-8"
    )


# --- Recherche avancée (Regex sur les mots indexés) avec lemmatisation ---
@app.route('/search_advanced')
def search_advanced():
    start_time = time.time()
    regex = request.args.get('regex', '')
    sort_by = request.args.get('sort_by', 'count').lower()

    if not regex:
        return jsonify({"error": "Paramètre 'regex' requis"}), 400

    try:
        pattern = re.compile(regex, re.IGNORECASE)
    except re.error:
        return jsonify({"error": "Regex invalide"}), 400

    results_by_book = {}

    # 🔍 Regex sur mots originaux de la base
    matched_words = [w for w in word_to_books.keys() if pattern.fullmatch(w)]

    for word in matched_words:
        for book_id in word_to_books[word]:
            title = book_titles.get(book_id, "Inconnu")
            count = word_counts[word][book_id]

            if book_id not in results_by_book:
                results_by_book[book_id] = {
                    "title": title,
                    "occurrences": 0,
                    "matched_words": set(),
                    "pagerank_score": pagerank_scores.get(book_id, 0),
                    "jaccard_score": get_jaccard(book_id),
                    "Titres similaires": neighbors_func(book_id, top_n=2, exclude_titles={title})
                }

            results_by_book[book_id]["occurrences"] += count
            results_by_book[book_id]["matched_words"].add(word)

    # Transformer en liste finale
    results = []
    for r in results_by_book.values():
        r["matched_words"] = sorted(list(r["matched_words"]))
        results.append(r)

    # Tri
    if sort_by == 'count':
        results.sort(key=lambda x: x['occurrences'], reverse=True)
    elif sort_by == 'pagerank':
        results.sort(key=lambda x: x['pagerank_score'], reverse=True)
    elif sort_by == 'jaccard':
        results.sort(key=lambda x: x['jaccard_score'], reverse=True)
    end_time = time.time()
    time_seconds = round(end_time - start_time, 4)

    return Response(
        json.dumps({
            "regex": regex,
            "sort_by": sort_by,
            "results": results,
            "time_seconds": time_seconds
        }, indent=2, ensure_ascii=False),
        content_type="application/json; charset=utf-8"
    )

# -----------------------------
# LANCEMENT DU SERVEUR
# -----------------------------
if __name__ == "__main__":
    print("Démarrage du backend multilingue sur http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
