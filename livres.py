# download_gutenberg_books.py

import os
import requests
import time


# Dossier de sauvegarde
OUTPUT_DIR = "data/books"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Nombre minimum de livres à récupérer
TARGET_COUNT = 1664
# Nombre de mots minimum par livre
MIN_WORD_COUNT = 10000


GUTENDEX_API = "https://gutendex.com/books"

def fetch_book_metadata(page=1, page_size=100):
    """Retourne une liste de métadonnées de livres depuis Gutendex."""
    params = {
        "page": page,
        "page_size": page_size
    }
    r = requests.get(GUTENDEX_API, params=params)
    r.raise_for_status()
    return r.json()

def download_text(book_id, formats):
    """Tente de télécharger la version ‘.txt’ du livre. Retourne texte ou None."""
    # Cherche une URL .txt dans formats
    for fmt, url in formats.items():
        if fmt.endswith("text/plain; charset=utf-8") or fmt.endswith("text/plain"):
            try:
                r = requests.get(url, timeout=60)
                if r.status_code == 200:
                    return r.text
            except Exception as e:
                print(f"  erreur téléchargement livre {book_id} via {url}: {e}")

    fallback = f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"
    try:
        r = requests.get(fallback, timeout=60)
        if r.status_code == 200:
            return r.text
    except Exception as e:
        print(f"  fallback erreur pour livre {book_id}: {e}")
    return None

def word_count(text):
    return len(text.split())

def sanitize_filename(name):
    # enlever caractères non autorisés
    return "".join(c for c in name if c.isalnum() or c in (' ', '_', '-')).rstrip()

def main():
    valid_count = 0
    page = 1
    visited_ids = set()

    while valid_count < TARGET_COUNT:
        meta = fetch_book_metadata(page=page, page_size=100)
        books = meta.get("results", [])
        if not books:
            print("Aucun livre récupéré à la page", page)
            break

        for book in books:
            book_id = book.get("id")
            if book_id in visited_ids:
                continue
            visited_ids.add(book_id)

            title = book.get("title", "").strip()
            formats = book.get("formats", {})

            print(f"Tentative livre id={book_id}, titre='{title}' ...")

            text = download_text(book_id, formats)
            if not text:
                print(f"  → téléchargement impossible, on passe")
                continue

            wc = word_count(text)
            if wc < MIN_WORD_COUNT:
                print(f"  → livre trop court ({wc} mots), on passe")
                continue

            # Enregistrer
            safe_title = sanitize_filename(title)[:50]  # limiter la longueur
            filename = f"book_{valid_count+1:04d}_{book_id}_{safe_title}.txt"
            filepath = os.path.join(OUTPUT_DIR, filename)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(text)
            valid_count += 1
            print(f" ajouté ({wc} mots) — total validés = {valid_count}")

            if valid_count >= TARGET_COUNT:
                print("Atteint le nombre cible de livres:", TARGET_COUNT)
                return

            # Pause légère pour ne pas surcharger serveur
            time.sleep(1)

        page += 1
        # Pause entre pages
        time.sleep(2)

    print("Finished. Livres valides obtenus:", valid_count)

if __name__ == "__main__":
    main()
