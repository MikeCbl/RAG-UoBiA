# RAG do pytań prawnych — ustawa o broni i amunicji

System **Retrieval-Augmented Generation (RAG)** odpowiadający na pytania dotyczące polskiej ustawy o broni i amunicji oraz powiązanych rozporządzeń. Model **nie zgaduje z pamięci** — wyszukuje właściwy fragment w dokumentach i na jego podstawie udziela odpowiedzi, wskazując podstawę prawną (artykuł / paragraf).

---

## Opis systemu

Rozwiązanie wczytuje dokumenty PDF (w tym zeskanowane — przez OCR), dzieli je na jednostki redakcyjne (artykuły / paragrafy), buduje hybrydowy indeks wyszukiwania (BM25 + embeddingi), a następnie odpowiada na pytania na podstawie odnalezionych przepisów. Całą bazę pytań można przetworzyć wsadowo i wyznaczyć skuteczność systemu.

### Wyniki ewaluacji

| Metryka                | Wartość   |
| ---------------------- | --------- |
| Liczba pytań testowych | 119       |
| Pytania poprawne       | 104       |
| **Accuracy**           | **87,4%** |

<img src="./wyniki_rag.svg">

---

## Architektura

```
Dokumenty PDF
      │
      ▼
  Ekstrakcja tekstu (PyMuPDF + Tesseract OCR dla skanów)
      │
      ▼
  Chunking po jednostkach redakcyjnych (Art. / §)
      │
      ├─── BM25 (leksykalny)
      │                     ╲
      │                      ► Wynik hybrydowy → top-k fragmentów
      │                     ╱
      └─── Embeddingi BAAI/bge-m3 (semantyczny)
                            │
                            ▼
              Qwen3-8B (4-bit) — generacja odpowiedzi
                            │
                            ▼
              Odpowiedź + podstawa prawna
```

### Komponenty

| Komponent               | Technologia                                                      |
| ----------------------- | ---------------------------------------------------------------- |
| Model językowy          | `Qwen/Qwen3-8B` (kwantyzacja 4-bit NF4)                          |
| Embeddingi              | `BAAI/bge-m3` (wielojęzyczne, 1024 dim)                          |
| Wyszukiwanie leksykalne | BM25 (`rank-bm25`)                                               |
| Ekstrakcja tekstu       | PyMuPDF + Tesseract OCR (pol)                                    |
| Weryfikacja wierności   | NLI: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` |

---

## Dokumenty w bazie wiedzy

| Plik              | Zawartość                                            | Fragmentów |
| ----------------- | ---------------------------------------------------- | ---------- |
| `D19990549Lj.pdf` | Ustawa o broni i amunicji (1999)                     | 138        |
| `D20000234L.pdf`  | Rozporządzenie — strzelnice                          | 9          |
| `D20000390.pdf`   | Rozporządzenie — przechowywanie (skan OCR)           | 3          |
| `D20230364.pdf`   | Rozporządzenie — przechowywanie, noszenie, ewidencja | 23         |

Łącznie: **173 fragmenty** w indeksie.

---

## Tryby pracy

### Tryb ABCD — wybór wariantu

Model wybiera jedną z podanych odpowiedzi (A/B/C/…) i wskazuje podstawę prawną. Umożliwia obiektywną ewaluację (`accuracy`).

```
ODPOWIEDŹ: C
PODSTAWA: Art. 5 pkt 2
```

### Tryb otwarty — swobodna odpowiedź

Model odpowiada na pytanie otwarte, cytując przepis i wskazując jego źródło.

```
Łuska nie jest istotną częścią broni lub amunicji.
Podstawa prawna: art. 5 pkt 2 i 3 ustawy z dnia 19 maja 1999 r. o broni palnej i amunicji.
```

---

## Inżynieria promptów

System prompt wymusza oparcie odpowiedzi **wyłącznie na dostarczonym kontekście**:

> _„Jesteś asystentem prawnym. Odpowiadasz WYŁĄCZNIE na podstawie dostarczonego kontekstu z ustawy i rozporządzeń. Jeśli w kontekście nie ma odpowiedzi, napisz: 'Brak podstawy w dostarczonych przepisach.'. Zawsze wskazuj podstawę prawną (numer artykułu lub paragrafu). Nie zmyślaj przepisów."_

---

## Wymagania

### Środowisko

- **Google Colab** z GPU (T4 lub lepsza — minimum 15 GB VRAM)
- Python 3.10+

### Biblioteki

```
transformers>=4.51
accelerate
bitsandbytes
sentence-transformers
rank-bm25
pymupdf
scikit-learn
matplotlib
pytesseract
pillow
tesseract-ocr (system, z pakietem pol)
```

Instalacja:

```bash
pip install -U "transformers>=4.51" accelerate bitsandbytes
pip install sentence-transformers rank-bm25 pymupdf scikit-learn matplotlib pytesseract pillow
apt-get install -y tesseract-ocr tesseract-ocr-pol
```

---

## Uruchomienie

1. Otwórz notebook `RAG_Projekt_LLM.ipynb` w Google Colab (Runtime → **T4 GPU**).
2. (Opcjonalnie) Zamontuj Dysk Google i ustaw `USE_DRIVE_CACHE = True`, aby wagi modelu były cachowane między sesjami.
3. Uruchamiaj komórki kolejno od góry.
4. Wgraj pliki PDF (ustawa + rozporządzenia) do `/content/` lub skonfiguruj ścieżki w zmiennej `DOCS`.
5. Plik z pytaniami testowymi (`qc_mniejsze.json`) umieść w `/content/`.

### Format pliku z pytaniami (`qc_mniejsze.json`)

```json
[
  {
    "kategoria": "Nazwa kategorii",
    "pytanie": "Treść pytania",
    "odpowiedz": "Treść wariantu",
    "czy_poprawna": 1
  }
]
```

Wiersze z tym samym `pytanie` są grupowane w warianty A/B/C/… Poprawny wariant to ten z `czy_poprawna = 1`.

---

## Parametry kluczowe

| Parametr         | Wartość   | Opis                                                  |
| ---------------- | --------- | ----------------------------------------------------- |
| `MAX_CHARS`      | 1200      | Maksymalna długość fragmentu (znaków)                 |
| `OVERLAP`        | 150       | Zakładka przy cięciu długich jednostek                |
| `top_k`          | 4         | Liczba fragmentów przekazywanych do modelu            |
| `alpha`          | 0.5       | Waga embeddingów w wyniku hybrydowym (1−α = BM25)     |
| `temperature`    | 0.2       | Kreatywność modelu (niska = przewidywalne odpowiedzi) |
| `max_new_tokens` | 384 / 160 | Limit długości odpowiedzi (otwarty / ABCD)            |
| `load_in_4bit`   | True      | Kwantyzacja 4-bit (~4× mniej VRAM)                    |

---

## Weryfikacja wierności (NLI)

Moduł opcjonalny — sprawdza metodą NLI (Natural Language Inference), czy odpowiedź **wynika** z pobranego fragmentu (`entailment`), jest z nim **sprzeczna** (`contradiction`), czy **neutralna**. Działa jako automatyczny detektor halucynacji.

---

## Eksport wyników

Po ewaluacji wsadowej generowane są dwa pliki:

- `wyniki_rag.txt` — raport tekstowy z predykcjami i kluczem odpowiedzi
- `wyniki_rag.svg` — wykres słupkowy poprawnych i błędnych odpowiedzi

---

## Test groundingu

Sekcja 9 notebooka porównuje odpowiedź **z RAG** (na podstawie PDF) i **bez RAG** (sama pamięć modelu). Różnica potwierdza, że system faktycznie czyta przepisy, a nie odpowiada z pretreningu.

---

## Możliwe rozszerzenia

- Dołączenie wyroków sądowych lub interpretacji do korpusu
- Tryb konwersacyjny z pamięcią dialogu
- Porównanie modeli (Qwen3-4B, Qwen2.5-7B-Instruct) na tej samej bazie pytań
- Wielomodalne wejście (skan + zdjęcie dokumentu)
