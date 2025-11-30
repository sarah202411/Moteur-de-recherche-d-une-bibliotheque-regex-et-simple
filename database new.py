import os
import pickle
import networkx as nx
from langdetect import detect, DetectorFactory
import spacy
from multiprocessing import Pool, cpu_count

# -----------------------------
# CONFIGURATION
# -----------------------------
BOOKS_FOLDER = r"C:\Users\sarah\Desktop\Master 2 Sorbonne\DAAR\Projet 3\books"
INDEX_FILE = "inverted_index_multilang.pkl"
CACHE_FILE = "graph_cache_multilang.pkl"

STOPWORDS = {
    'the', 'and', 'for', 'are', 'but', 'not', 'you', 'your', 'was', 'were',
    'le', 'la', 'les', 'des', 'une', 'un', 'dans', 'pour', 'par', 'sur', 'avec', 'est', 'aux', 'ces',
    'el', 'la', 'los', 'las', 'y', 'de', 'por', 'con', 'que', 'en', 'un', 'una'
}

DetectorFactory.seed = 0
CHUNK_SIZE = 100_000

# -----------------------------

# -----------------------------
SPACY_MODELS = {
    'english': spacy.load("en_core_web_sm", disable=["parser", "ner"]),
    'french': spacy.load("fr_core_news_sm", disable=["parser", "ner"]),
    'spanish': spacy.load("es_core_news_sm", disable=["parser", "ner"]),
    'german': spacy.load("de_core_news_sm", disable=["parser", "ner"]),
    'italian': spacy.load("it_core_news_sm", disable=["parser", "ner"]),
    'portuguese': spacy.load("pt_core_news_sm", disable=["parser", "ner"]),
    'dutch': spacy.load("nl_core_news_sm", disable=["parser", "ner"])
}
for nlp in SPACY_MODELS.values():
    nlp.max_length = 2_000_000

# -----------------------------
# FONCTIONS
# -----------------------------
def detect_language(text):
    try:
        lang = detect(text)
        if lang in SPACY_MODELS:
            return lang
    except:
        pass
    return 'english'

def clean_and_tokenize(text, lang='english'):
    nlp = SPACY_MODELS.get(lang, SPACY_MODELS['english'])
    stems_list = []
    stem_counts = {}

    for start in range(0, len(text), CHUNK_SIZE):
        chunk = text[start:start+CHUNK_SIZE].lower()
        doc = nlp(chunk)
        for token in doc:
            if token.is_alpha and len(token.text) >= 3 and token.text not in STOPWORDS:
                lemma = token.lemma_
                stems_list.append(lemma)
                stem_counts[lemma] = stem_counts.get(lemma, 0) + 1

    return stems_list, stem_counts

def process_file(args):
    """Traite un fichier : détection langue + tokenization"""
    i, filename = args
    filepath = os.path.join(BOOKS_FOLDER, filename)
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    title = filename.replace(".txt", "").strip().lower()
    lang = detect_language(content)
    stems, stem_counts = clean_and_tokenize(content, lang)
    return i, title, stems, stem_counts

# -----------------------------
# BUILD INDEX + GRAPH
# -----------------------------
def build_index_and_graph():
    files = [f for f in os.listdir(BOOKS_FOLDER) if f.endswith(".txt")]
    total_files = len(files)

    # Parallelisation
    print("Lecture et indexation (lemmatisation multilingue) en parallèle...")
    args_list = list(enumerate(files, 1))
    pool = Pool(processes=cpu_count())

    word_to_books = {}
    word_counts = {}
    book_to_words = {}
    book_titles = {}

    for i, title, stems, stem_counts in pool.imap_unordered(process_file, args_list):
        book_titles[i] = title
        book_to_words[i] = set(stems)

        for lemma, count in stem_counts.items():
            word_to_books.setdefault(lemma, set()).add(i)
            word_counts.setdefault(lemma, {})[i] = count

        if i % 10 == 0 or i == total_files:
            print(f"{i}/{total_files} livres traités ({(i/total_files)*100:.1f}%)")

    pool.close()
    pool.join()

    # Sauvegarde index
    print("Sauvegarde de l’index multilingue...")
    with open(INDEX_FILE, "wb") as f:
        pickle.dump({
            "word_to_books": word_to_books,
            "word_counts": word_counts,
            "book_to_words": book_to_words,
            "book_titles": book_titles
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Graphe Jaccard
    print(f"Construction du graphe Jaccard ({total_files} livres)...")
    G = nx.Graph()
    book_ids = list(book_to_words.keys())
    for i, id1 in enumerate(book_ids):
        words1 = book_to_words[id1]
        for id2 in book_ids[i + 1:]:
            words2 = book_to_words[id2]
            inter = len(words1 & words2)
            if inter == 0:
                continue
            union = len(words1 | words2)
            G.add_edge(id1, id2, weight=inter / union)
        if (i + 1) % max(1, total_files // 20) == 0 or (i + 1) == total_files:
            print(f"{i + 1}/{total_files} livres traités ({((i + 1)/total_files)*100:.1f}%)")

    print("Calcul du PageRank...")
    pagerank_scores = nx.pagerank(G, weight='weight')
    print("PageRank calculé ")

    with open(CACHE_FILE, "wb") as f:
        pickle.dump({
            "pagerank_scores": pagerank_scores,
            "graph": G,
            "book_ids": book_ids
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Graphe et PageRank sauvegardés dans {CACHE_FILE}")

# -----------------------------
# EXÉCUTION
# -----------------------------
if __name__ == "__main__":
    if not os.path.exists(BOOKS_FOLDER):
        raise FileNotFoundError(f"Le dossier {BOOKS_FOLDER} n'existe pas.")
    build_index_and_graph()
