import re
import os
import spacy
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ENGLISH_FILE = "english_text.txt"
UKRAINIAN_FILE = "ukrainian_text.txt"

RESULTS_FOLDER = "results"


def create_results_folder():
    #створення папки для результатів
    if not os.path.exists(RESULTS_FOLDER):
        os.makedirs(RESULTS_FOLDER)


def read_text(filename):
    #перевірка чи файл існує
    if not os.path.exists(filename):
        print(f"Помилка: файл {filename} не знайдено.")
        return None

    with open(filename, "r", encoding="utf-8") as file:
        text = file.read().strip()

    #перевірка чи файл не пустий
    if not text:
        print(f"Помилка: файл {filename} порожній.")
        return None

    return text


def save_text(filename, text):
    #збереження тексту у файл
    with open(os.path.join(RESULTS_FOLDER, filename), "w", encoding="utf-8") as file:
        file.write(text)


def clean_text(text):
    #очищення тексту
    text = text.lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-zа-яіїєґ\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_text(text):
    #поділ тексту на дві частини
    words = text.split()

    if len(words) < 10:
        print("Помилка: текст занадто короткий для поділу.")
        return None, None

    middle = len(words) // 2

    part_1 = " ".join(words[:middle])
    part_2 = " ".join(words[middle:])

    return part_1, part_2


def vectorize_count(texts):
    #векторизація методом countvectorizer
    vectorizer = CountVectorizer()
    vectors = vectorizer.fit_transform(texts)

    feature_names = vectorizer.get_feature_names_out()
    matrix = vectors.toarray()

    return feature_names, matrix


def vectorize_tfidf(texts):
    #векторизація методом tf-idf
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(texts)

    feature_names = vectorizer.get_feature_names_out()
    matrix = vectors.toarray()

    return feature_names, matrix


def calculate_similarity(matrix):
    #розрахунок схожості текстів
    similarity = cosine_similarity(matrix)
    return similarity


def save_vector_results(filename, feature_names, matrix, labels):
    #збереження результатів векторизації
    df = pd.DataFrame(matrix, columns=feature_names, index=labels)
    df.to_csv(os.path.join(RESULTS_FOLDER, filename), encoding="utf-8-sig", sep=";")


def save_similarity_results(filename, similarity_matrix, labels):
    #збереження результатів схожості
    df = pd.DataFrame(similarity_matrix, columns=labels, index=labels)
    df.to_csv(os.path.join(RESULTS_FOLDER, filename), encoding="utf-8-sig", sep=";")


def pos_tag_text(text, nlp):
    #pos tagging тексту
    doc = nlp(text)

    result_lines = []
    pos_counter = Counter()

    for token in doc:
        if token.is_alpha:
            result_lines.append(f"{token.text};{token.pos_};{token.lemma_}")
            pos_counter[token.pos_] += 1

    return result_lines, pos_counter


def save_pos_results(filename, pos_lines):
    #збереження pos тегів
    text = "word;pos;lemma\n" + "\n".join(pos_lines)
    save_text(filename, text)


def save_pos_counter(filename, counter):
    #збереження кількості pos тегів
    lines = ["pos;count"]

    for pos, count in counter.most_common():
        lines.append(f"{pos};{count}")

    save_text(filename, "\n".join(lines))


def plot_pos_counter(counter, title, filename):
    #побудова графіка pos тегів
    labels = list(counter.keys())
    values = list(counter.values())

    plt.figure(figsize=(10, 6))
    plt.bar(labels, values)
    plt.title(title)
    plt.xlabel("POS tag")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_FOLDER, filename))
    plt.close()


def main():
    print("Початок...")

    create_results_folder()

    print("Завантаження моделей spaCy...")

    try:
        nlp_en = spacy.load("en_core_web_sm")
        nlp_uk = spacy.load("uk_core_news_sm")
    except OSError:
        print("Помилка: не встановлені моделі spaCy.")
        print("Виконайте команди:")
        print("py -m spacy download en_core_web_sm")
        print("py -m spacy download uk_core_news_sm")
        return

    english_text = read_text(ENGLISH_FILE)
    ukrainian_text = read_text(UKRAINIAN_FILE)

    if english_text is None or ukrainian_text is None:
        print("Роботу програми зупинено через помилку у вхідних файлах.")
        return

    clean_english = clean_text(english_text)
    clean_ukrainian = clean_text(ukrainian_text)

    if not clean_english or not clean_ukrainian:
        print("Помилка: після очищення один із текстів порожній.")
        return

    save_text("01_clean_english_text.txt", clean_english)
    save_text("02_clean_ukrainian_text.txt", clean_ukrainian)

    en_part_1, en_part_2 = split_text(clean_english)
    uk_part_1, uk_part_2 = split_text(clean_ukrainian)

    if en_part_1 is None or uk_part_1 is None:
        print("Роботу програми зупинено через занадто короткий текст.")
        return

    texts_for_vectorization = [
        en_part_1,
        en_part_2,
        clean_english,
        uk_part_1,
        uk_part_2,
        clean_ukrainian
    ]

    labels = [
        "EN_part_1",
        "EN_part_2",
        "EN_full",
        "UK_part_1",
        "UK_part_2",
        "UK_full"
    ]

    print("Векторизація методом CountVectorizer...")

    try:
        count_features, count_matrix = vectorize_count(texts_for_vectorization)
        count_similarity = calculate_similarity(count_matrix)

        save_vector_results("03_count_vectors.csv", count_features, count_matrix, labels)
        save_similarity_results("04_count_similarity.csv", count_similarity, labels)
    except ValueError:
        print("Помилка: неможливо виконати CountVectorizer.")
        return

    print("Векторизація методом TF-IDF...")

    try:
        tfidf_features, tfidf_matrix = vectorize_tfidf(texts_for_vectorization)
        tfidf_similarity = calculate_similarity(tfidf_matrix)

        save_vector_results("05_tfidf_vectors.csv", tfidf_features, tfidf_matrix, labels)
        save_similarity_results("06_tfidf_similarity.csv", tfidf_similarity, labels)
    except ValueError:
        print("Помилка: неможливо виконати TF-IDF.")
        return

    print("POS tagging англійського тексту...")
    en_pos_lines, en_pos_counter = pos_tag_text(english_text, nlp_en)

    save_pos_results("07_pos_english.csv", en_pos_lines)
    save_pos_counter("08_pos_english_count.csv", en_pos_counter)
    plot_pos_counter(en_pos_counter, "English text POS frequency", "09_pos_english_chart.png")

    print("POS tagging українського тексту...")
    uk_pos_lines, uk_pos_counter = pos_tag_text(ukrainian_text, nlp_uk)

    save_pos_results("10_pos_ukrainian.csv", uk_pos_lines)
    save_pos_counter("11_pos_ukrainian_count.csv", uk_pos_counter)
    plot_pos_counter(uk_pos_counter, "Ukrainian text POS frequency", "12_pos_ukrainian_chart.png")

    #формування підсумкового файлу
    summary = []
    summary.append("Результати лабораторної роботи №3")
    summary.append("")
    summary.append("Використані методи векторизації:")
    summary.append("1. CountVectorizer")
    summary.append("2. TF-IDF")
    summary.append("")
    summary.append("Порівняння виконано за допомогою cosine similarity.")
    summary.append("")
    summary.append("CountVectorizer similarity:")
    summary.append(pd.DataFrame(count_similarity, columns=labels, index=labels).to_string())
    summary.append("")
    summary.append("TF-IDF similarity:")
    summary.append(pd.DataFrame(tfidf_similarity, columns=labels, index=labels).to_string())
    summary.append("")
    summary.append("POS tagging:")
    summary.append("Для англійського тексту використано модель en_core_web_sm.")
    summary.append("Для українського тексту використано модель uk_core_news_sm.")
    summary.append("")
    summary.append("Висновок:")
    summary.append("Векторизація дозволяє перетворити текст у числове представлення та порівнювати тексти між собою.")
    summary.append("POS tagging дозволяє визначити структуру тексту за частинами мови.")
    summary.append("Найбільша схожість очікується між частинами одного тексту та повним текстом тієї ж мови.")

    save_text("13_summary.txt", "\n".join(summary))

    print("Готово! Результати збережено у папку results.")


if __name__ == "__main__":
    main()