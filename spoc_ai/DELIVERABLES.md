# ReviewLens - project deliverables and working notes

## Project summary

ReviewLens is a prototype that helps a business explore customer reviews.
It predicts the sentiment of each review and groups recurring words into
exploratory themes. The output is intended to support, not replace, human review.

## Current files

- [README.md](README.md): installation, operation and technical details.
- [app.py](app.py) and [reviewlens.py](reviewlens.py): application and analysis code.
- [requirements.txt](requirements.txt): Python dependencies.
- [data/sample_reviews.csv](data/sample_reviews.csv): 12 synthetic demonstration reviews.
- [index.html](index.html), [app.js](app.js), and [styles.css](styles.css):
  the static browser app for GitHub Pages.
- [tests/test_reviewlens.py](tests/test_reviewlens.py): focused unit tests.

## Implementation and sources

- Local user interface: [Streamlit](https://streamlit.io/), with
  [Plotly](https://plotly.com/python/) charts.
- Static user interface: JavaScript with
  [Transformers.js](https://huggingface.co/docs/transformers.js), using the
  ONNX conversion of the sentiment model for browser inference.
- Sentiment: the pre-trained
  [nlptown/bert-base-multilingual-uncased-sentiment model](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment)
  predicts one to five stars. The application maps 1-2 stars to negative,
  3 to neutral, and 4-5 to positive.
- Themes: TF-IDF and non-negative matrix factorization (NMF) using
  [scikit-learn](https://scikit-learn.org/); the random seed is fixed at 42.
- Other dependencies: [pandas](https://pandas.pydata.org/),
  [Transformers](https://huggingface.co/docs/transformers/) and
  [PyTorch](https://pytorch.org/).
- Data: the included sample is synthetic, generated for this project with AI
  assistance. It is not a real customer dataset.

Check the licenses and usage conditions of any model, package or external data
before the final submission. Record the actual versions used for the demo.

## AI tool use and implementation prompt

An AI assistant using Copilot SDK in VS Code was used to frame the project and
to generate and revise the prototype code, documentation and tests. The first
two user prompts were:

1. The assignment PDF was provided with the request:

   > Here is a group project to complete. Suggest technical options based on the PDF; I want you to develop one specific topic.

   The assistant proposed ReviewLens.

2. After ReviewLens was recommended, the user requested its implementation:

   > Okay, go with this option and iterate until the technical work is complete. Do you need any more input?

The original prompts were in French; English translations are shown here. The
second refers to the previous proposal: a Python/Streamlit application combining
a Hugging Face sentiment model and TF-IDF/NMF topic extraction. Add further
prompts here only if the team actually uses them to implement the tool.

## Validation status

- Nine unit tests passed in the original environment. They cover input
  validation, sentiment label mapping, a simulated classifier call and topic
  extraction; they do not evaluate the real model.
- The interface started and the example data produced topic assignments.
- The actual sentiment-model download and inference were **not** verified in
  that environment: a certificate error prevented downloading the model.
- No accuracy, F1-score or business impact has been measured. The model's
  displayed confidence is not a measured accuracy.

