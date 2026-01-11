import spacy
import re

nlp = spacy.load("en_core_web_sm")

def preprocess_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    doc = nlp(text)

    return " ".join([token.lemma_ for token in doc if not token.is_stop])
