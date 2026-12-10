const MAX_REVIEWS = 1000;
const MODEL_ID = "Xenova/bert-base-multilingual-uncased-sentiment";
const MODEL_PACKAGE_URL =
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";

const SAMPLE_REVIEWS = [
  { review_id: "R-001", product: "Écouteurs", review: "Le son est excellent et la batterie tient toute la journée. Je les recommande !" },
  { review_id: "R-002", product: "Livraison", review: "La livraison a été rapide et le colis était parfaitement emballé." },
  { review_id: "R-003", product: "Cafetière", review: "La machine est facile à utiliser, mais le café n'est pas assez chaud." },
  { review_id: "R-004", product: "Chaussures", review: "La taille ne correspond pas au guide et le retour a été compliqué." },
  { review_id: "R-005", product: "Application", review: "Application intuitive, commande simple et très bon suivi de livraison." },
  { review_id: "R-006", product: "Écouteurs", review: "The sound quality is great and the battery lasts for hours. Very happy with this purchase." },
  { review_id: "R-007", product: "Service client", review: "Le service client a répondu rapidement et a réglé mon problème." },
  { review_id: "R-008", product: "Cafetière", review: "La machine est jolie mais le réservoir est trop petit et difficile à nettoyer." },
  { review_id: "R-009", product: "Livraison", review: "The package arrived late and the box was damaged. Disappointing experience." },
  { review_id: "R-010", product: "Chaussures", review: "Confortables et de bonne qualité, je les porte tous les jours." },
  { review_id: "R-011", product: "Application", review: "The app is slow and I could not track my order for two days." },
  { review_id: "R-012", product: "Service client", review: "Réponse correcte, mais le remboursement a pris plus de temps que prévu." },
];

const STOP_WORDS = new Set(
  `the a an and or but is are was were it this that to of for in on with my me we our you your i very not at as be have has had from so they them their le la les un une des du de et ou mais est sont etait ete ce cette ces pour dans avec mon ma mes je nous vous il elle on tres pas plus au aux en qui que quoi dont une`.split(" "),
);
const SENTIMENTS = [
  { key: "Positif", color: "#2e8b67", css: "positive" },
  { key: "Neutre", color: "#d69a16", css: "neutral" },
  { key: "Négatif", color: "#d45d5d", css: "negative" },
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
  `${SAMPLE_REVIEWS.length} avis`;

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
    ? `${rows.length} avis prêts à être analysés.`
    : "Importez un fichier CSV pour commencer.";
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
    ? "Analyse en cours…"
    : "Analyser les avis";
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
  if (quoted) throw new Error("Le CSV contient un champ entre guillemets non terminé.");
  row.push(cell);
  if (row.some((value) => value.trim() !== "")) rows.push(row);
  if (rows.length < 2) throw new Error("Le CSV ne contient aucun avis à analyser.");

  const headers = rows[0].map((header, index) =>
    (index === 0 ? header.replace(/^\uFEFF/, "") : header).trim(),
  );
  if (!headers.includes("review")) {
    throw new Error("Le CSV doit contenir une colonne nommée « review ».");
  }
  const records = rows.slice(1);
  if (records.length > MAX_REVIEWS) {
    throw new Error(`Le fichier dépasse la limite de ${MAX_REVIEWS} avis.`);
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
    throw new Error("Aucun avis non vide n’a été trouvé dans le fichier.");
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
    throw new Error(`Étiquette de sentiment inattendue reçue du modèle : ${label}`);
  }
  return {
    rating: `${rating} étoile${rating > 1 ? "s" : ""}`,
    sentiment: rating <= 2 ? "Négatif" : rating === 3 ? "Neutre" : "Positif",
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
        ? `Thème ${assignments[index] + 1}`
        : "Non attribué",
  }));
  const total = latestResults.length;
  const counts = Object.fromEntries(
    SENTIMENTS.map(({ key }) => [
      key,
      latestResults.filter((row) => row.sentiment === key).length,
    ]),
  );

  document.querySelector("#metric-total").textContent = total;
  document.querySelector("#metric-positive").textContent = counts.Positif;
  document.querySelector("#metric-neutral").textContent = counts.Neutre;
  document.querySelector("#metric-negative").textContent = counts["Négatif"];
  document.querySelector("#donut-total").textContent = total;
  document.querySelector("#table-count").textContent = `${total} avis`;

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
    SENTIMENTS.map(({ key }) => `${key} : ${counts[key]}`).join(", "),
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
            <span class="topic-count">${topic.count} avis</span>
          </div>`,
      )
      .join("");
  } else {
    topicsList.innerHTML =
      '<p class="empty-topics">Pas assez de vocabulaire commun pour faire ressortir des thèmes. Essayez un lot d’avis plus varié.</p>';
  }

  const outputHeaders = [
    ...headers,
    "sentiment",
    "note prédite",
    "confiance modèle",
    "thème",
  ];
  document.querySelector("#results-head").innerHTML =
    `<tr>${outputHeaders.map((header) => `<th scope="col">${escapeHtml(header)}</th>`).join("")}</tr>`;
  document.querySelector("#results-body").innerHTML = latestResults
    .map(
      (row) =>
        `<tr>${headers.map((header) => `<td>${escapeHtml(row[header] ?? "")}</td>`).join("")}` +
        `<td><span class="sentiment-pill ${row.sentiment === "Positif" ? "positive" : row.sentiment === "Neutre" ? "neutral" : "negative"}">${row.sentiment}</span></td>` +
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
    "note prédite",
    "confiance modèle",
    "thème",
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
      "Les fichiers sont lus localement et ne sont envoyés à aucun serveur.";
    updateInputSummary();
    return;
  }
  try {
    const parsed = parseCsv(await file.text());
    importedRows = parsed.rows;
    inputHeaders = parsed.headers;
    fileStatus.textContent =
      `${file.name} — ${parsed.rows.length} avis importés.` +
      (parsed.blankCount ? ` ${parsed.blankCount} ligne(s) vide(s) ignorée(s).` : "");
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
  setBusy(true, "Chargement du modèle de sentiment…");
  try {
    const classifier = await getClassifier();
    setBusy(true, "Analyse des avis dans votre navigateur…");
    const rawPredictions = await classifier(
      rows.map((row) => String(row.review).trim()),
      { batch_size: 8, truncation: true, max_length: 512 },
    );
    if (!Array.isArray(rawPredictions) || rawPredictions.length !== rows.length) {
      throw new Error("Le modèle a renvoyé un résultat inattendu.");
    }
    const predictions = rawPredictions.map((prediction) => ({
      ...normalizeSentiment(prediction.label),
      score: prediction.score,
    }));
    renderResults(rows, source === "sample" ? Object.keys(rows[0]) : inputHeaders, predictions);
  } catch (error) {
    showError(
      `L’analyse a échoué. Vérifiez votre connexion, puis réessayez. Détail : ${error.message}`,
    );
  } finally {
    setBusy(false);
  }
});

document.querySelector("#download-button").addEventListener("click", downloadCsv);
setSource("sample");
updateInputSummary();
