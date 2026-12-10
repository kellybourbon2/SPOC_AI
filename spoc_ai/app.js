const MAX_REVIEWS = 1000;
const MODEL_ID = "Xenova/bert-base-multilingual-uncased-sentiment";
const MODEL_PACKAGE_URL =
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";

const SAMPLE_REVIEWS = [
  { review_id: "R-001", product: "Headphones", review: "The sound is excellent and the battery lasts all day. I highly recommend them!" },
  { review_id: "R-002", product: "Shipping", review: "Delivery was fast and the package was perfectly packed." },
  { review_id: "R-003", product: "Coffee maker", review: "The machine is easy to use, but the coffee is not hot enough." },
  { review_id: "R-004", product: "Shoes", review: "The sizing does not match the guide and the return was complicated." },
  { review_id: "R-005", product: "App", review: "The app is intuitive, ordering is easy, and delivery updates are excellent." },
  { review_id: "R-006", product: "Headphones", review: "The sound quality is great and the battery lasts for hours. Very happy with this purchase." },
  { review_id: "R-007", product: "Customer service", review: "Customer service responded quickly and resolved my issue." },
  { review_id: "R-008", product: "Coffee maker", review: "The machine looks nice, but the tank is too small and difficult to clean." },
  { review_id: "R-009", product: "Shipping", review: "The package arrived late and the box was damaged. Disappointing experience." },
  { review_id: "R-010", product: "Shoes", review: "Comfortable and well made; I wear them every day." },
  { review_id: "R-011", product: "App", review: "The app is slow and I could not track my order for two days." },
  { review_id: "R-012", product: "Customer service", review: "The response was helpful, but the refund took longer than expected." },
];

const STOP_WORDS = new Set(
  `the a an and or but is are was were it this that to of for in on with my me we our you your i very not at as be have has had from so they them their le la les un une des du de et ou mais est sont etait ete ce cette ces pour dans avec mon ma mes je nous vous il elle on tres pas plus au aux en qui que quoi dont une`.split(" "),
);
const SENTIMENTS = [
  { key: "Positive", color: "#2e8b67", css: "positive" },
  { key: "Neutral", color: "#d69a16", css: "neutral" },
  { key: "Negative", color: "#d45d5d", css: "negative" },
];

const sampleTab = document.querySelector("#sample-tab");
const uploadTab = document.querySelector("#upload-tab");
const samplePanel = document.querySelector("#sample-panel");
const uploadPanel = document.querySelector("#upload-panel");
const fileInput = document.querySelector("#csv-file");
const uploadZone = document.querySelector(".upload-zone");
const fileStatus = document.querySelector("#file-status");
const inputSummary = document.querySelector("#input-summary");
const analyzeButton = document.querySelector("#analyze-button");
const notice = document.querySelector("#notice");
const noticeText = document.querySelector("#notice-text");
const errorMessage = document.querySelector("#error-message");
const resultsSection = document.querySelector("#results-section");

let source = "sample";
let importedRows = null;
let inputHeaders = [];
let latestResults = [];
let classifierPromise = null;

document.querySelector("#sample-count").textContent =
  `${SAMPLE_REVIEWS.length} reviews`;

function setSource(nextSource) {
  source = nextSource;
  const isSample = source === "sample";
  sampleTab.classList.toggle("is-active", isSample);
  uploadTab.classList.toggle("is-active", !isSample);
  sampleTab.setAttribute("aria-pressed", String(isSample));
  uploadTab.setAttribute("aria-pressed", String(!isSample));
  samplePanel.hidden = !isSample;
  uploadPanel.hidden = isSample;
  errorMessage.hidden = true;
  resultsSection.hidden = true;
  updateInputSummary();
}

function currentRows() {
  return source === "sample" ? SAMPLE_REVIEWS : importedRows;
}

function updateInputSummary() {
  const rows = currentRows();
  inputSummary.textContent = rows
    ? `${rows.length} reviews ready to analyze.`
    : "Upload a CSV file to get started.";
  analyzeButton.disabled = !rows?.length;
}

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
  notice.hidden = true;
}

function setBusy(isBusy, message = "") {
  analyzeButton.disabled = isBusy || !currentRows()?.length;
  analyzeButton.querySelector("span:first-child").textContent = isBusy
    ? "Analyzing…"
    : "Analyze reviews";
  noticeText.textContent = message;
  notice.hidden = !isBusy;
  if (isBusy) errorMessage.hidden = true;
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;
  let blankCount = 0;

  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (quoted) {
      if (character === '"' && text[index + 1] === '"') {
        cell += '"';
        index += 1;
      } else if (character === '"') {
        quoted = false;
      } else {
        cell += character;
      }
    } else if (character === '"' && cell.length === 0) {
      quoted = true;
    } else if (character === ",") {
      row.push(cell);
      cell = "";
    } else if (character === "\n" || character === "\r") {
      if (character === "\r" && text[index + 1] === "\n") index += 1;
      row.push(cell);
      if (row.some((value) => value.trim() !== "")) {
        rows.push(row);
      } else {
        blankCount += 1;
      }
      row = [];
      cell = "";
    } else {
      cell += character;
    }
  }
  if (quoted) throw new Error("The CSV contains an unterminated quoted field.");
  row.push(cell);
  if (row.some((value) => value.trim() !== "")) rows.push(row);
  if (rows.length < 2) throw new Error("The CSV does not contain any reviews to analyze.");

  const headers = rows[0].map((header, index) =>
    (index === 0 ? header.replace(/^\uFEFF/, "") : header).trim(),
  );
  if (!headers.includes("review")) {
    throw new Error('The CSV must contain a column named "review".');
  }
  const records = rows.slice(1);
  if (records.length > MAX_REVIEWS) {
    throw new Error(`The file exceeds the limit of ${MAX_REVIEWS} reviews.`);
  }
  const normalizedRows = records.map((values) =>
    Object.fromEntries(
      headers.map((header, index) => [header, values[index] ?? ""]),
    ),
  );
  const validRows = normalizedRows.filter(
    (record) => String(record.review ?? "").trim() !== "",
  );
  blankCount += normalizedRows.length - validRows.length;
  if (!validRows.length) {
    throw new Error("No non-empty reviews were found in the file.");
  }
  return { headers, rows: validRows, blankCount };
}

function normalizeSentiment(label) {
  const normalized = String(label).toLowerCase();
  const match = normalized.match(/\b([1-5])\b/);
  const star = match ? Number(match[1]) : null;
  const labelIndex = normalized.match(/label[_\s-]?([0-4])\b/);
  const rating = star ?? (labelIndex ? Number(labelIndex[1]) + 1 : null);
  if (rating === null) {
    throw new Error(`Unexpected sentiment label received from the model: ${label}`);
  }
  return {
    rating: `${rating} star${rating > 1 ? "s" : ""}`,
    sentiment: rating <= 2 ? "Negative" : rating === 3 ? "Neutral" : "Positive",
  };
}

async function getClassifier() {
  if (!classifierPromise) {
    classifierPromise = import(MODEL_PACKAGE_URL)
      .then(({ env, pipeline }) => {
        env.allowLocalModels = false;
        return pipeline("text-classification", MODEL_ID, { dtype: "q8" });
      })
      .catch((error) => {
        classifierPromise = null;
        throw error;
      });
  }
  return classifierPromise;
}

function makeTopics(reviews) {
  if (reviews.length < 3) return { topics: [], assignments: [] };
  const documents = reviews.map((review) => {
    const counts = new Map();
    const tokens = review
      .toLocaleLowerCase()
      .normalize("NFD")
      .replace(/\p{Diacritic}/gu, "")
      .match(/[\p{L}\p{N}]{2,}/gu) ?? [];
    for (const token of tokens) {
      if (!STOP_WORDS.has(token)) counts.set(token, (counts.get(token) ?? 0) + 1);
    }
    return counts;
  });

  const docFrequency = new Map();
  const documentLengths = documents.map((counts) =>
    [...counts.values()].reduce((total, count) => total + count, 0),
  );
  const termFrequencySums = new Map();
  documents.forEach((counts) => {
    for (const [token, count] of counts) {
      docFrequency.set(token, (docFrequency.get(token) ?? 0) + 1);
      termFrequencySums.set(token, (termFrequencySums.get(token) ?? 0) + count);
    }
  });
  const candidates = [...docFrequency.entries()]
    .filter(([, frequency]) => frequency > 1)
    .map(([token, frequency]) => ({
      token,
      frequency,
      score:
        (termFrequencySums.get(token) ?? 0) *
        (Math.log((1 + documents.length) / (1 + frequency)) + 1),
    }))
    .sort((left, right) => right.score - left.score || left.token.localeCompare(right.token))
    .slice(0, Math.min(5, reviews.length));

  if (candidates.length < 2) return { topics: [], assignments: [] };
  const assignments = documents.map((counts, documentIndex) => {
    const length = documentLengths[documentIndex];
    let bestIndex = -1;
    let bestScore = 0;
    candidates.forEach(({ token, frequency }, index) => {
      const count = counts.get(token) ?? 0;
      const score = length
        ? (count / length) * (Math.log((1 + documents.length) / (1 + frequency)) + 1)
        : 0;
      if (score > bestScore) {
        bestScore = score;
        bestIndex = index;
      }
    });
    return bestIndex;
  });

  const topics = candidates.map(({ token }, topicIndex) => {
    const memberIndexes = assignments
      .map((assignment, index) => (assignment === topicIndex ? index : -1))
      .filter((index) => index >= 0);
    const termScores = new Map();
    memberIndexes.forEach((index) => {
      for (const [term, count] of documents[index]) {
        termScores.set(term, (termScores.get(term) ?? 0) + count);
      }
    });
    const terms = [...termScores.entries()]
      .sort((left, right) => right[1] - left[1] || left[0].localeCompare(right[0]))
      .slice(0, 5)
      .map(([term]) => term);
    return { label: token, terms, count: memberIndexes.length };
  });
  return { topics, assignments };
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);
}

function renderResults(rows, headers, predictions) {
  inputHeaders = [...headers];
  const { topics, assignments } = makeTopics(rows.map((row) => row.review));
  latestResults = rows.map((row, index) => ({
    ...row,
    sentiment: predictions[index].sentiment,
    rating: predictions[index].rating,
    confidence: Number(predictions[index].score).toFixed(3),
    theme:
      assignments[index] >= 0
        ? `Topic ${assignments[index] + 1}`
        : "Unassigned",
  }));
  const total = latestResults.length;
  const counts = Object.fromEntries(
    SENTIMENTS.map(({ key }) => [
      key,
      latestResults.filter((row) => row.sentiment === key).length,
    ]),
  );

  document.querySelector("#metric-total").textContent = total;
  document.querySelector("#metric-positive").textContent = counts.Positive;
  document.querySelector("#metric-neutral").textContent = counts.Neutral;
  document.querySelector("#metric-negative").textContent = counts.Negative;
  document.querySelector("#donut-total").textContent = total;
  document.querySelector("#table-count").textContent = `${total} reviews`;

  let degree = 0;
  const segments = SENTIMENTS.map(({ key, color }) => {
    const start = degree;
    degree += (counts[key] / total) * 360;
    return `${color} ${start}deg ${degree}deg`;
  });
  document.querySelector("#sentiment-donut").style.background =
    `conic-gradient(${segments.join(", ")})`;
  document.querySelector("#sentiment-donut").setAttribute(
    "aria-label",
    SENTIMENTS.map(({ key }) => `${key}: ${counts[key]}`).join(", "),
  );
  document.querySelector("#sentiment-legend").innerHTML = SENTIMENTS.map(
    ({ key, color }) =>
      `<li><span class="legend-dot" style="background:${color}"></span><span>${key}</span><strong>${counts[key]}</strong></li>`,
  ).join("");

  const topicsList = document.querySelector("#topics-list");
  if (topics.length) {
    topicsList.innerHTML = topics
      .map(
        (topic, index) => `
          <div class="topic-item">
            <span class="topic-number">${index + 1}</span>
            <span class="topic-terms">${escapeHtml(topic.terms.join(" · "))}</span>
            <span class="topic-count">${topic.count} reviews</span>
          </div>`,
      )
      .join("");
  } else {
    topicsList.innerHTML =
      '<p class="empty-topics">Not enough shared vocabulary to identify topics. Try a more varied set of reviews.</p>';
  }

  const outputHeaders = [
    ...headers,
    "sentiment",
    "predicted rating",
    "model confidence",
    "topic",
  ];
  document.querySelector("#results-head").innerHTML =
    `<tr>${outputHeaders.map((header) => `<th scope="col">${escapeHtml(header)}</th>`).join("")}</tr>`;
  document.querySelector("#results-body").innerHTML = latestResults
    .map(
      (row) =>
        `<tr>${headers.map((header) => `<td>${escapeHtml(row[header] ?? "")}</td>`).join("")}` +
        `<td><span class="sentiment-pill ${row.sentiment === "Positive" ? "positive" : row.sentiment === "Neutral" ? "neutral" : "negative"}">${row.sentiment}</span></td>` +
        `<td>${escapeHtml(row.rating)}</td><td>${escapeHtml(row.confidence)}</td><td>${escapeHtml(row.theme)}</td></tr>`,
    )
    .join("");
  resultsSection.hidden = false;
}

function downloadCsv() {
  if (!latestResults.length) return;
  const headers = [
    ...inputHeaders,
    "sentiment",
    "predicted rating",
    "model confidence",
    "topic",
  ];
  const quote = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const csv = [
    headers.map(quote).join(","),
    ...latestResults.map((row) => headers.map((header) => quote(row[header])).join(",")),
  ].join("\r\n");
  const url = URL.createObjectURL(
    new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = "reviewlens_results.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

sampleTab.addEventListener("click", () => setSource("sample"));
uploadTab.addEventListener("click", () => setSource("upload"));

fileInput.addEventListener("change", async () => {
  const [file] = fileInput.files ?? [];
  importedRows = null;
  inputHeaders = [];
  if (!file) {
    fileStatus.textContent =
      "Files are read locally and are never uploaded to a server.";
    updateInputSummary();
    return;
  }
  try {
    const parsed = parseCsv(await file.text());
    importedRows = parsed.rows;
    inputHeaders = parsed.headers;
    fileStatus.textContent =
      `${file.name} — ${parsed.rows.length} reviews imported.` +
      (parsed.blankCount ? ` ${parsed.blankCount} blank row(s) skipped.` : "");
    errorMessage.hidden = true;
  } catch (error) {
    fileStatus.textContent = file.name;
    showError(error.message);
  }
  updateInputSummary();
  resultsSection.hidden = true;
});

uploadZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  uploadZone.classList.add("is-dragging");
});
uploadZone.addEventListener("dragleave", () => {
  uploadZone.classList.remove("is-dragging");
});
uploadZone.addEventListener("drop", (event) => {
  event.preventDefault();
  uploadZone.classList.remove("is-dragging");
  const [file] = event.dataTransfer?.files ?? [];
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  fileInput.dispatchEvent(new Event("change"));
});

analyzeButton.addEventListener("click", async () => {
  const rows = currentRows();
  if (!rows?.length) return;
  setBusy(true, "Loading sentiment model…");
  try {
    const classifier = await getClassifier();
    setBusy(true, "Analyzing reviews in your browser…");
    const rawPredictions = await classifier(
      rows.map((row) => String(row.review).trim()),
      { batch_size: 8, truncation: true, max_length: 512 },
    );
    if (!Array.isArray(rawPredictions) || rawPredictions.length !== rows.length) {
      throw new Error("The model returned an unexpected result.");
    }
    const predictions = rawPredictions.map((prediction) => ({
      ...normalizeSentiment(prediction.label),
      score: prediction.score,
    }));
    renderResults(rows, source === "sample" ? Object.keys(rows[0]) : inputHeaders, predictions);
  } catch (error) {
    showError(
      `Analysis failed. Check your connection and try again. Details: ${error.message}`,
    );
  } finally {
    setBusy(false);
  }
});

document.querySelector("#download-button").addEventListener("click", downloadCsv);
setSource("sample");
updateInputSummary();
