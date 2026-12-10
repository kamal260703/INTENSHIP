
import os
import nltk

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import wordnet
from nltk import pos_tag

from docx import Document
from pypdf import PdfReader


# Download required NLTK resources
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("averaged_perceptron_tagger_eng")


# 1. Extract text from document
def extract_text(file_path):

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".txt":
        with open(file_path, "r", encoding="utf-8") as file:
            return file.read()

    elif extension == ".docx":
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs)

    elif extension == ".pdf":
        reader = PdfReader(file_path)
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    else:
        raise ValueError("Only TXT, PDF and DOCX files are supported.")


# 2. Convert POS tag into WordNet POS
def get_wordnet_pos(tag):

    if tag.startswith("J"):
        return wordnet.ADJ

    elif tag.startswith("V"):
        return wordnet.VERB

    elif tag.startswith("N"):
        return wordnet.NOUN

    elif tag.startswith("R"):
        return wordnet.ADV

    else:
        return wordnet.NOUN


# 3. Initialize stemmer and lemmatizer
ps = PorterStemmer()
lemmatizer = WordNetLemmatizer()


# 4. Get document path from user
file_path = input("Enter the document path: ").strip().strip('"')


try:

    # Extract document text
    text = extract_text(file_path)

    print("\n========== ORIGINAL TEXT ==========")
    print(text)

    # Sentence tokenization
    sentences = sent_tokenize(text)

    print("\n========== SENTENCE TOKENIZATION ==========")
    for sentence in sentences:
        print(sentence)

    # Word tokenization
    words = word_tokenize(text)

    print("\n========== WORD TOKENIZATION ==========")
    print(words)

    # POS tagging for better lemmatization
    tagged_words = pos_tag(words)

    print("\n========== STEMMING AND LEMMATIZATION ==========")

    print(f"{'WORD':<20}{'STEMMING':<20}{'LEMMATIZATION'}")
    print("-" * 60)

    for word, tag in tagged_words:

        if word.isalpha():

            # Porter stemming
            stem = ps.stem(word)

            # Lemmatization
            pos = get_wordnet_pos(tag)
            lemma = lemmatizer.lemmatize(word, pos=pos)

            print(f"{word:<20}{stem:<20}{lemma}")

    print("\nDocument processing completed!")

except FileNotFoundError:
    print("Error: File not found. Please check the document path.")

except Exception as e:
    print("Error:", e)
