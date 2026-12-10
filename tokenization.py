
import os
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from docx import Document
from pypdf import PdfReader

# Download required NLTK resources
nltk.download("punkt")
nltk.download("punkt_tab")


# 1. Extract text from document
def extract_text(file_path):

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".txt":

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

    elif extension == ".docx":

        doc = Document(file_path)

        text = "\n".join(
            paragraph.text for paragraph in doc.paragraphs
        )

    elif extension == ".pdf":

        reader = PdfReader(file_path)

        text = "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    else:
        raise ValueError("Unsupported file format")

    return text


# 2. Tokenization
def tokenize_document(text):

    # Sentence tokenization
    sentences = sent_tokenize(text)

    # Word tokenization
    words = word_tokenize(text)

    return sentences, words


# 3. Main program
file_path = input("Enter document path: ").strip().strip('"')

try:

    text = extract_text(file_path)

    sentences, words = tokenize_document(text)

    print("\n========== EXTRACTED TEXT ==========")
    print(text)

    print("\n========== SENTENCE TOKENS ==========")

    for i, sentence in enumerate(sentences, start=1):
        print(i, sentence)

    print("\n========== WORD TOKENS ==========")
    print(words)

    print("\n========== TOKEN COUNT ==========")
    print("Total Sentences:", len(sentences))
    print("Total Word Tokens:", len(words))

except Exception as e:
    print("Error:", e)
