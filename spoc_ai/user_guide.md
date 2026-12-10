# ReviewLens User Guide

**Open the app:** <https://kellybourbon2.github.io/SPOC_AI/spoc_ai/>

ReviewLens helps you explore customer-review sentiment and recurring topics. It
is a demonstration tool: use its results to guide human review, not as a
stand-alone decision system.

## 1. Quick start

1. Open the app in a modern browser.
2. Choose **Sample data** to try the built-in synthetic reviews, or choose
   **Upload a CSV** to analyze your own data.
3. If uploading, select a CSV file or drop it in the upload area.
4. Choose **Analyze reviews** and wait for the results.
5. Review the sentiment summary, topic keywords, and individual rows. Choose
   **Download CSV** to save the results.

The first analysis downloads the model (about 169 MB) and may take several
minutes. Keep your internet connection available until loading is complete.

## 2. Prepare a CSV

The file must be comma-separated, include a header row, and contain a column
named exactly `review` (lowercase). Put one review in each row.

```csv
review_id,product,review
101,Headphones,"The sound is clear and the battery lasts all day."
102,Coffee maker,"Easy to use, but the coffee is not hot enough."
```

- The maximum is **1,000 data rows per analysis**.
- Rows with empty review text are skipped.
- Other columns are retained in the results and downloaded CSV.
- If an upload is rejected, check the `review` header, row limit, and that at
  least one review contains text.

<!-- PAGE BREAK -->

## 3. Suggestions for useful analysis

- **Start with Sample data.** This confirms the app loads and shows you the
  result format; those reviews are synthetic and are not evidence about your
  customers.
- **Define a question first.** For example, investigate delivery complaints or
  compare feedback about a particular product. The app does not filter or
  compare groups for you, so prepare separate CSVs when you need separate
  groups.
- **Use a representative batch.** Include a fair range of relevant reviews.
  Remove duplicate rows and unrelated text before upload if they would distort
  the picture.
- **Read the underlying reviews.** Check examples behind positive, neutral, and
  negative predictions, especially when they seem surprising.
- **Treat topics as leads.** Topic keywords can suggest recurring subjects;
  inspect the reviews before deciding what those subjects mean.
- **Save and document your work.** Download the CSV and record which dataset
  and time period it represents if you will compare results later.

## 4. Understand the results

The sentiment model predicts a rating from one to five stars. ReviewLens groups
ratings **1-2 as Negative**, **3 as Neutral**, and **4-5 as Positive**. The
results table includes the review, predicted sentiment, predicted rating, model
confidence, and an exploratory topic assignment.

The browser version uses local keyword grouping for topics. The Streamlit
version uses TF-IDF and NMF. Their topic results may differ even for the same
reviews.

<!-- PAGE BREAK -->

## 5. Limits and important warnings

> **Do not use these predictions as verified facts or as the sole basis for a
> business, employment, financial, or customer-service decision.**

- Predictions can be wrong, biased, or inconsistent. ReviewLens has not been
  validated for operational use.
- Model confidence is not measured accuracy and does not guarantee that a
  prediction is correct.
- The model is multilingual, but quality varies by language, domain, writing
  style, and context. Sarcasm, slang, mixed-language text, and very short
  comments may be difficult to classify.
- Topic keywords are exploratory groupings, not validated categories or proof
  of a cause. They can miss themes or group unrelated comments.
- The app accepts at most 1,000 data rows per analysis. Larger datasets must be
  split into batches; results from separate batches are not automatically
  combined.

## 6. Privacy and data handling

In the static browser app, CSV files are read locally and reviews are analyzed
in your browser; review content is not uploaded to an app server. The app does
download its library code and model files from external providers, including
jsDelivr and Hugging Face.

Use synthetic or approved data. Do not upload personal, confidential, or
otherwise restricted information unless you are authorized and your
organization's policies allow it. If you run Streamlit on a shared or remote
machine, do not assume that machine is private.

<!-- PAGE BREAK -->

## 7. Troubleshooting

- **The model will not load:** check your internet connection and retry. The
  first model download is large and may take several minutes. A managed or
  corporate network may block the required providers.
- **The CSV is rejected:** confirm it is comma-separated, has a header named
  `review`, contains at least one non-empty review, and has no more than 1,000
  data rows.
- **Results look unexpected:** inspect the original review text, then consider
  language, sarcasm, spelling, and missing context. Do not treat confidence as
  proof.
- **Topics are empty or unhelpful:** try a larger, more varied batch with
  repeated vocabulary. Topic extraction is exploratory and may not find useful
  groups in every dataset.

## 8. Run the Streamlit version locally

From the repository root on Linux or macOS:

```bash
python -m pip install -r spoc_ai/requirements.txt
python -m streamlit run spoc_ai/app.py
```

On Windows, open PowerShell in the `spoc_ai` folder and run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Python 3.10-3.12 is recommended. The first local analysis also downloads the
model from Hugging Face.
