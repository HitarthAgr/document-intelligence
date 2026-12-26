# Multimodal Document Intelligence System

Ask questions about PDFs, scans and photos, and pull their details out as structured data. Every answer points to the page it came from, with the supporting line highlighted.

![A tilted, shadowed scan with its table and text read out](docs/scanned_page.png)

## What it does

- **Reads any page.** Digital PDFs are read directly. Scans and photos are straightened, cleaned with OpenCV and read with Tesseract.
- **Finds tables**, including on scanned pages.
- **Answers questions** with Gemini, using both the text and the page images, so it can read charts too.
- **Checks its own quotes.** Each quote the model gives is looked up in the source text. Quotes that are not there are marked with a warning.
- **Extracts fields** from invoices, resumes and research papers, or any fields you name, and exports JSON. The document type is suggested from its wording. Invoice sums are recalculated to catch misread digits.

## Set up

You need Python 3.10 or newer.

1. Install Tesseract.
   - Windows: use the installer from https://github.com/UB-Mannheim/tesseract/wiki
   - macOS: `brew install tesseract`
   - Ubuntu: `sudo apt install tesseract-ocr`
2. Install the Python packages into a virtual environment, from this folder:

   ```
   python -m venv venv
   venv\Scripts\python -m pip install -r requirements.txt
   ```

   On macOS or Linux, write `venv/bin/python` instead of `venv\Scripts\python`, here and below.
3. Get a free API key from https://aistudio.google.com. Copy `.env.example` to `.env` and paste the key into it. Git ignores `.env`, so the key stays out of your repository.
4. Start the app:

   ```
   venv\Scripts\python -m streamlit run app.py
   ```

Without a key, reading, keyword search and the page view still work.

## Host a public demo

Demo mode lets visitors use your Gemini key within limits. Turn it on with `DEMO_MODE=true`. When it is off, no limits apply, so never host the app publicly with your key and demo mode off.

On [Streamlit Community Cloud](https://share.streamlit.io):

1. Push this project to GitHub.
2. Create an app from the repository, with `app.py` as the main file. Tesseract is installed from `packages.txt`.
3. In the app's settings, open **Secrets** and add these lines. **Keep the quotes around `"true"`**: Streamlit ignores the setting without them, and the limits stay off.

   ```toml
   GOOGLE_API_KEY = "your key"
   DEMO_MODE = "true"
   ```
4. Open the app and check that the sidebar shows how many requests are left.

On other hosts, set the same names as environment variables.

| Setting | Default | Meaning |
|---|---|---|
| `DEMO_MODE` | off | Turns on everything in this section |
| `DEMO_VISITOR_LIMIT` | 10 | Questions and field extractions per visitor per day |
| `DEMO_DAILY_LIMIT` | 100 | Requests per day from all visitors together |
| `CHAT_MODEL` | `gemini-3.5-flash-lite` | The model that answers |
| `BACKUP_MODEL` | `gemini-3.6-flash` | Used when the first model fails, for example because it is busy |

In demo mode:

- Uploads are limited to 3 files at a time and 25 pages per file, and the sample files are on by default.
- Visitors can type in their own key, which removes the request limits but not the upload limits.
- Building a search index counts once toward the daily limit. The index of the sample files is shared, so opening the demo does not use up the day's requests.
- If Gemini returns an error, the request is given back. The real reason is written to the app's log with keys removed. One request can make more than one API call: a question searches first, then answers, and a large index is built in batches.
- Visitors are recognised by a scrambled (salted hash) form of their IP address, so reloading the page does not reset their count. People on the same network share one count, and a VPN gets around it, so the daily limit is the real protection. If the host does not pass on the address, the count is per session instead.
- Counts are kept in memory. They start again at midnight UTC, and also when the app restarts.
- Google also limits each key, and the free tier can be lower than 100 requests a day. See your limits in AI Studio. Set a quota or budget for the key in Google's console as well.

## How it works

```mermaid
flowchart LR
    A[PDF or image] --> B{Has a text layer?}
    B -->|Yes| C[pdfplumber: words and tables]
    B -->|No| D[OpenCV: straighten, clean, find table grid]
    D --> E[Tesseract OCR]
    C --> F[Lines with page positions]
    E --> F
    F --> G[Chunks, one page each]
    G --> H[BM25 + embeddings, merged by rank]
    H --> I[Gemini: text and page images]
    I --> J[Quotes checked and highlighted]
    F --> K[Gemini: fields that fit a Pydantic schema]
```

| File | Job |
|---|---|
| `docintel/ingest.py` | Opens files and decides between direct reading and OCR |
| `docintel/preprocess.py` | Straightening, shadow removal, noise removal, table grid detection |
| `docintel/ocr.py` | Runs Tesseract and puts words into lines and table cells |
| `docintel/retrieval.py` | Chunking, BM25, embedding search and rank fusion |
| `docintel/llm.py` | Question answering and quote checking |
| `docintel/extract.py` | Schemas, field extraction and invoice checks |
| `docintel/limits.py` | Demo limits, and keeping API keys out of messages and logs |
| `app.py` | The Streamlit interface |

### Design choices

- **Why two kinds of search?** Embeddings match meaning ("guarantee" finds "warranty"). BM25 matches exact strings such as invoice numbers, which embeddings often miss.
- **Why merge by rank?** BM25 scores and cosine similarity are on different scales, so adding them is meaningless. Reciprocal rank fusion uses only the order of the results.
- **Why remove ruling lines before OCR?** In testing, Tesseract skipped most of the text inside bordered tables. The lines are found first, used to locate the cells, then painted out.
- **Why no vector database?** The index covers the files open in one session, which is small enough to search in memory with NumPy.

## OCR results

Run `venv\Scripts\python scripts/evaluate_ocr.py` to reproduce these (install `requirements-dev.txt` first). CER is the character error rate and WER is the word error rate. Lower is better.

| Condition | CER, plain Tesseract | CER, this pipeline | WER, plain Tesseract | WER, this pipeline |
|---|---|---|---|---|
| Clean page | 0.0% | 0.0% | 0.0% | 0.0% |
| Tilted 2 degrees | 0.0% | 0.0% | 0.0% | 0.0% |
| Tilted 6 degrees | 58.9% | 0.0% | 82.6% | 0.0% |
| Dark shadow | 37.9% | 0.0% | 38.9% | 0.0% |
| Heavy grain | 100.0% | 0.5% | 100.0% | 2.5% |
| Tilt, shadow and grain | 86.4% | 3.2% | 88.8% | 7.2% |

These come from three computer-generated English pages, each printed at three text sizes, then artificially damaged. The clean-up steps were developed against the same kinds of damage, so expect more errors on real photos.

## Tests

```
venv\Scripts\python -m pip install -r requirements-dev.txt
venv\Scripts\python -m pytest
```

The tests use a stand-in for Gemini, so they need no key. GitHub Actions runs them on every push.

## Limits

- Handwriting is not supported.
- Page images are reduced to 5000 pixels on the longest side before OCR, to limit memory use.
- Tables on scans are found only if they have visible borders.
- Curved or folded pages are not flattened. Only tilt up to about 10 degrees is corrected.
- With a key, document text and page images are sent to Google. Check Google's terms before using private documents on the free tier.
- The sample files are made up. `venv\Scripts\python scripts/make_samples.py` recreates them.
