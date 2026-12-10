# ReviewLens

ReviewLens turns customer reviews into an overview of sentiment and recurring
topics to investigate. The application is designed as a short, reproducible
demonstration: it includes synthetic sample data, accepts CSV files, and exports
the results.

## Technical approach

- **Sentiment**: a pretrained multilingual model,
  [`nlptown/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment),
  predicts a rating from 1 to 5 stars. ReviewLens groups ratings 1–2 as
  negative, 3 as neutral, and 4–5 as positive.
- **Topics**: TF-IDF with unigrams and bigrams, followed by NMF
  (`scikit-learn`). Topics are exploratory keywords and are not guaranteed to
  have business-specific labels.
- **Local interface**: Streamlit with Plotly charts.
- **Static interface**: JavaScript, published on GitHub Pages and run in the
  browser.
- **Sample data**: `data/sample_reviews.csv` contains synthetic reviews created
  for this project, not real customer data.

After the model is downloaded, reviews are processed locally. The initial
download requires an internet connection; no inference API key is needed. The
model is intended for multilingual text reviews, but quality can vary by
language and context.

## GitHub Pages version

The project also includes a static version, published by GitHub Actions to
GitHub Pages from `spoc_ai/`. It runs the analysis in the browser and supports
CSV uploads, sentiment predictions, exploratory topics, a results table, and
CSV export. The site is available at:

<https://kellybourbon2.github.io/SPOC_AI/spoc_ai/>

For step-by-step instructions, recommendations, limitations, and warnings, see
the [ReviewLens user guide (PDF)](user_guide.pdf) or its
[editable Markdown source](user_guide.md).

The Pages version does not run Python, Streamlit, PyTorch, or scikit-learn. It
downloads the Transformers.js-compatible ONNX model from Hugging Face and runs
inference in the browser. The quantized model files are about 169 MB and require
an internet connection on first load. Reviews and CSV files stay on your device;
only library code and model files are retrieved from their providers. Topics in
this version are local keyword groupings and do not exactly reproduce
TF-IDF + NMF.

To test the static site locally, serve `index.html` over HTTP rather than
opening it with `file://` (JavaScript modules are blocked in that mode). For
example, from the `spoc_ai/` directory, run:

```bash
python -m http.server 8000
```

Then open <http://localhost:8000> in your browser. The Streamlit version below
is also available for testing the original PyTorch model and NMF algorithm.

## Install and run

From the repository root on Linux or macOS, install the dependencies in your
active Python environment and start Streamlit:

```bash
python -m pip install -r spoc_ai/requirements.txt
python -m streamlit run spoc_ai/app.py
```

### Windows (PowerShell)

1. If needed, install Python 3.12 from
   [python.org](https://www.python.org/downloads/), and select **Add Python to
   PATH** during setup. Close and reopen PowerShell afterward. Python 3.10 or
   3.11 also works.
2. Change to the project's `spoc_ai` directory and verify Python:

```powershell
cd "C:\path\to\SPOC_AI\spoc_ai"
python --version
```

Replace the path with the location of your project. If `python` is not
recognized, check the installation and PATH before continuing.

3. Create a virtual environment and install the dependencies:

```powershell
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

These commands use the virtual environment's Python directly; you do not need
to activate it or change the PowerShell execution policy.

4. Start the application:

```powershell
python -m streamlit run app.py
```

Open the local address shown in the terminal if the browser does not open
automatically. Choose **Sample data**, then click **Analyze reviews**. The first
analysis downloads the model and may take a few minutes. Streamlit caches the
model for the session afterward. Check the chart, topics, table, and CSV
download.

To stop the application, return to the terminal and press `Ctrl+C`. Later
launches only require the command from step 4. If a certificate or model
download error occurs on a corporate network, contact your IT support team; do
not disable certificate verification.

## Use another review dataset

Upload a CSV file containing a `review` column, with one review per row. Other
columns (for example, `review_id` or `product`) are preserved in the export.
The prototype accepts up to 1,000 reviews per analysis and skips rows with
empty review text.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

All nine tests should finish with `OK`. They do not download the sentiment
analysis model and are not a substitute for end-to-end testing in the
application.

## Reproducibility and limitations

- `requirements.txt` lists the required dependencies. Python 3.10–3.12 is
  recommended for PyTorch package availability.
- Topic discovery uses a fixed random seed (`random_state=42`).
- Predictions are intended to support exploration, not to provide a perfect
  measure of customer satisfaction. Validate results on domain-specific,
  annotated reviews before making operational decisions.

## Sources and tools

- Model and model card: Hugging Face,
  `nlptown/bert-base-multilingual-uncased-sentiment`.
- Libraries: Streamlit, pandas, scikit-learn, Plotly, Transformers, and PyTorch.
  Record the installed versions with `pip freeze` for the final submission.
- Data: synthetic sample data created for this demonstration
  (`data/sample_reviews.csv`).
- AI assistants: Copilot and Claude Code.
