from medlens.ingestion.chunking import chunk_document
from medlens.schemas import Document, Section
from medlens.textutils import guess_language, split_sentences, tokenize


def test_sentence_split_keeps_abbreviations():
    s = split_sentences("Smith et al. reported gains. Results e.g. VA improved. Done.")
    assert s == ["Smith et al. reported gains.", "Results e.g. VA improved.", "Done."]


def test_tokenize_folds_accents_stopwords_plurals():
    assert tokenize("Les œdèmes maculaires diabétiques") == ["oedeme", "maculaire", "diabetique"]
    assert "anti-vegf" in tokenize("Anti-VEGF injections")


def test_guess_language():
    assert guess_language("Quel est le traitement de première ligne ?") == "fr"
    assert guess_language("What is the first-line treatment for glaucoma?") == "en"


def _doc(n_sentences: int) -> Document:
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(n_sentences))
    return Document(doc_id="D", title="T", sections=[Section(title="Methods", text=text), Section(title="Results", text="Short result.")])


def test_chunks_respect_size_overlap_and_sections():
    chunks = chunk_document(_doc(30), size_words=50, overlap_words=14)
    methods = [c for c in chunks if c.section == "Methods"]
    assert all(len(c.text.split()) <= 50 for c in chunks)
    assert len(methods) > 1
    # consecutive chunks share the overlapping trailing sentences
    assert methods[0].text.split(".")[-2].strip() in methods[1].text
    # sections are never mixed
    assert chunks[-1].section == "Results" and chunks[-1].text == "Short result."
    assert [c.position for c in chunks] == list(range(len(chunks)))
    assert chunks[0].contextualized().startswith("T | Methods\n")


def test_very_long_sentence_is_hard_split():
    doc = Document(doc_id="D", sections=[Section(text=" ".join(["word"] * 250) + ".")])
    chunks = chunk_document(doc, size_words=100, overlap_words=20)
    assert all(len(c.text.split()) <= 100 for c in chunks) and len(chunks) >= 3
