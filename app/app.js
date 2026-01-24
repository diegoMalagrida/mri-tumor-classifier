const URL_MODEL = "../model/";
let model;
let fullManifest;

const predEl = document.getElementById("pred");
const confEl = document.getElementById("conf");
const labelContainer = document.getElementById("label-container");
const thetaEl = document.getElementById("theta");
const thetaValEl = document.getElementById("thetaVal");
const previewImg = document.getElementById("preview");
const datasetGallery = document.getElementById("dataset-gallery");
const datasetCategories = document.getElementById("dataset-categories");
const runValidationBtn = document.getElementById("run-validation");
const validationProgress = document.getElementById("validation-progress");
const progressBar = document.getElementById("progress-bar");
const progressVal = document.getElementById("progress-val");
const matrixContainer = document.getElementById("matrix-container");
const confusionTable = document.getElementById("confusion-table");
const reportContainer = document.getElementById("report-container");
const reportTable = document.getElementById("report-table");

// Update threshold display
thetaEl.addEventListener("input", () => {
  thetaValEl.textContent = Number(thetaEl.value).toFixed(2);
});

runValidationBtn.addEventListener("click", runFullValidation);

async function init() {
  try {
    await tf.setBackend("webgl");
  } catch (e) {
    await tf.setBackend("cpu");
  }
  await tf.ready();

  // Load model
  model = await tmImage.load(URL_MODEL + "model.json", URL_MODEL + "metadata.json");

  // Load dataset library
  loadDatasetLibrary();
}

async function loadDatasetLibrary() {
  try {
    const response = await fetch("categories.json");
    fullManifest = await response.json();

    renderCategoryButtons();
    // Load first category by default
    if (fullManifest.categories.length > 0) {
      renderCategory(fullManifest.categories[0].folder);
    }
  } catch (err) {
    console.error("Error loading dataset library:", err);
    datasetGallery.innerHTML = "<p class='small' style='color: red;'>Error loading library.</p>";
  }
}

function renderCategoryButtons() {
  datasetCategories.innerHTML = "";
  fullManifest.categories.forEach(cat => {
    const btn = document.createElement("button");
    btn.textContent = cat.name;
    btn.className = "category-btn";
    btn.onclick = () => {
      // Clear active states
      document.querySelectorAll(".category-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderCategory(cat.folder);
    };
    datasetCategories.appendChild(btn);
  });

  // Set first button as active
  if (datasetCategories.firstChild) {
    datasetCategories.firstChild.classList.add("active");
  }
}

function renderCategory(folderName) {
  const category = fullManifest.categories.find(c => c.folder === folderName);
  if (!category) return;

  datasetGallery.innerHTML = "";
  category.samples.forEach(sample => {
    const imgPath = `${fullManifest.base_path}${category.folder}/${sample}`;
    const thumb = document.createElement("img");
    thumb.src = imgPath;
    thumb.className = "gallery-thumb";
    thumb.loading = "lazy"; // Important for large datasets
    thumb.onclick = () => selectFromDataset(imgPath);
    datasetGallery.appendChild(thumb);
  });
}

async function selectFromDataset(imgPath) {
  previewImg.src = imgPath;
  previewImg.style.display = "block";

  // Predict after image loads
  previewImg.onload = async () => {
    if (!model) return;
    await predict(previewImg);
  };
}

async function runFullValidation() {
  if (!fullManifest || !model) return;

  runValidationBtn.disabled = true;
  runValidationBtn.textContent = "ANALYZING...";
  validationProgress.style.display = "block";
  matrixContainer.style.display = "none";
  reportContainer.style.display = "none";

  const modelLabels = model.getClassLabels();
  const normalize = s => s.trim().toLowerCase();

  // Map "glioma" -> "Glioma" etc.
  const labelMap = {};
  for (const l of modelLabels) labelMap[normalize(l)] = l;

  // Init matrix
  const matrix = {};
  modelLabels.forEach(a => {
    matrix[a] = {};
    modelLabels.forEach(p => (matrix[a][p] = 0));
  });

  // Flatten list
  const allImages = [];
  fullManifest.categories.forEach(cat => {
    const actualLabel = labelMap[normalize(cat.folder)];
    if (!actualLabel) {
      console.warn("Carpeta no mapea a label del modelo:", cat.folder);
      return;
    }
    cat.samples.forEach(sample => {
      allImages.push({
        path: `${fullManifest.base_path}${cat.folder}/${sample}`,
        actual: actualLabel
      });
    });
  });

  const total = allImages.length;
  let processed = 0;

  // ✅ Ajusta esto
  const CONCURRENCY = 6;
  let currentIndex = 0;

  function updateProgress() {
    const percent = Math.round((processed / total) * 100);
    progressBar.style.width = percent + "%";
    progressVal.textContent = percent + "%";
  }

  async function loadImageElement(src) {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = src;
    await img.decode();
    return img;
  }

  async function worker() {
    while (currentIndex < allImages.length) {
      const item = allImages[currentIndex++];

      try {
        const img = await loadImageElement(item.path);

        const prediction = await tf.tidy(() => model.predict(img));

        let best = prediction[0];
        for (const p of prediction) {
          if (p.probability > best.probability) best = p;
        }

        const predLabel = best.className;

        matrix[item.actual][predLabel]++;

      } catch (e) {
        console.error("Error processing:", item.path, e);
      }

      processed++;
      if (processed % 5 === 0) updateProgress();

      // ✅ evita congelar UI y deja respirar al GC
      if (processed % 25 === 0) {
        await new Promise(r => setTimeout(r, 0));
      }
    }
  }

  await Promise.all(Array.from({ length: CONCURRENCY }, () => worker()));

  updateProgress();
  renderConfusionMatrix(modelLabels, matrix);

  const report = calculateClassificationReport(modelLabels, matrix);
  renderClassificationReport(modelLabels, report);

  matrixContainer.style.display = "block";
  reportContainer.style.display = "block";
  runValidationBtn.disabled = false;
  runValidationBtn.textContent = "RUN VALIDATION";
}


function renderConfusionMatrix(labels, matrix) {
  matrixContainer.style.display = "block";
  confusionTable.innerHTML = "";

  // Helper to capitalize
  const cap = s => s.charAt(0).toUpperCase() + s.slice(1);

  // Header row
  const headerRow = document.createElement("tr");
  headerRow.innerHTML = "<th>Actual \\ Predicted</th>";
  labels.forEach(l => {
    const th = document.createElement("th");
    th.textContent = cap(l);
    headerRow.appendChild(th);
  });
  confusionTable.appendChild(headerRow);

  // Data rows
  labels.forEach(actual => {
    const row = document.createElement("tr");
    const labelY = document.createElement("td");
    labelY.className = "matrix-label-y";
    labelY.textContent = cap(actual);
    row.appendChild(labelY);

    labels.forEach(pred => {
      const cell = document.createElement("td");
      cell.className = "matrix-cell";
      const value = matrix[actual][pred];
      cell.textContent = value;

      // Calculate background intensity
      const totalInRow = labels.reduce((acc, l) => acc + matrix[actual][l], 0);
      const ratio = totalInRow > 0 ? value / totalInRow : 0;

      if (actual === pred) {
        cell.style.backgroundColor = `rgba(46, 125, 50, ${Math.min(0.05 + ratio * 0.5, 0.4)})`;
        cell.style.fontWeight = ratio > 0.5 ? "700" : "500";
      } else if (value > 0) {
        cell.style.backgroundColor = `rgba(198, 40, 40, ${Math.min(0.05 + ratio * 0.5, 0.3)})`;
      }

      row.appendChild(cell);
    });
    confusionTable.appendChild(row);
  });
}

function calculateClassificationReport(labels, matrix) {
  const report = {};
  let totalSupport = 0;
  let totalAccuracy = 0;

  labels.forEach(label => {
    const tp = matrix[label][label];
    const fp = labels.filter(l => l !== label).reduce((acc, l) => acc + matrix[l][label], 0);
    const fn = labels.filter(l => l !== label).reduce((acc, l) => acc + matrix[label][l], 0);
    const support = labels.reduce((acc, l) => acc + matrix[label][l], 0);

    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = support > 0 ? tp / support : 0;
    const f1 = precision + recall > 0 ? 2 * (precision * recall) / (precision + recall) : 0;

    report[label] = { precision, recall, f1, support };
    totalSupport += support;
    totalAccuracy += tp;
  });

  // Calculate Global Averages
  const accuracy = totalSupport > 0 ? totalAccuracy / totalSupport : 0;

  const macro = { precision: 0, recall: 0, f1: 0, support: totalSupport };
  const weighted = { precision: 0, recall: 0, f1: 0, support: totalSupport };

  labels.forEach(label => {
    macro.precision += report[label].precision;
    macro.recall += report[label].recall;
    macro.f1 += report[label].f1;

    weighted.precision += report[label].precision * (report[label].support / totalSupport);
    weighted.recall += report[label].recall * (report[label].support / totalSupport);
    weighted.f1 += report[label].f1 * (report[label].support / totalSupport);
  });

  macro.precision /= labels.length;
  macro.recall /= labels.length;
  macro.f1 /= labels.length;

  return {
    classes: report,
    accuracy,
    macro,
    weighted
  };
}

function renderClassificationReport(labels, report) {
  reportContainer.style.display = "block";
  reportTable.innerHTML = "";

  const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
  const fmt = n => n.toFixed(2);

  // Header
  const header = document.createElement("tr");
  header.innerHTML = "<th>Metric \\ Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th>";
  reportTable.appendChild(header);

  // Class rows
  labels.forEach(l => {
    const r = report.classes[l];
    const row = document.createElement("tr");
    row.innerHTML = `
      <td class="report-label-x">${cap(l)}</td>
      <td>${fmt(r.precision)}</td>
      <td>${fmt(r.recall)}</td>
      <td>${fmt(r.f1)}</td>
      <td>${r.support}</td>
    `;
    reportTable.appendChild(row);
  });

  // Accuracy row
  const accRow = document.createElement("tr");
  accRow.className = "report-summary-row";
  accRow.innerHTML = `
    <td class="report-label-x" style="background-color: transparent !important; font-weight: normal;">Accuracy</td>
    <td colspan="2"></td>
    <td style="font-weight: 700;">${fmt(report.accuracy)}</td>
    <td>${report.weighted.support}</td>
  `;
  reportTable.appendChild(accRow);

  // Macro Avg
  const macroRow = document.createElement("tr");
  macroRow.innerHTML = `
    <td class="report-label-x">Macro Avg</td>
    <td>${fmt(report.macro.precision)}</td>
    <td>${fmt(report.macro.recall)}</td>
    <td>${fmt(report.macro.f1)}</td>
    <td>${report.macro.support}</td>
  `;
  reportTable.appendChild(macroRow);

  // Weighted Avg
  const weightedRow = document.createElement("tr");
  weightedRow.innerHTML = `
    <td class="report-label-x">Weighted Avg</td>
    <td>${fmt(report.weighted.precision)}</td>
    <td>${fmt(report.weighted.recall)}</td>
    <td>${fmt(report.weighted.f1)}</td>
    <td>${report.weighted.support}</td>
  `;
  reportTable.appendChild(weightedRow);
}

function showProbabilities(prediction) {
  labelContainer.innerHTML = "";

  prediction
    .sort((a, b) => b.probability - a.probability)
    .forEach((p) => {
      const item = document.createElement("div");
      item.className = "probability-item";

      const info = document.createElement("div");
      info.className = "probability-info";

      const label = document.createElement("span");
      label.textContent = p.className;

      const value = document.createElement("span");
      value.textContent = (p.probability * 100).toFixed(1) + "%";

      info.appendChild(label);
      info.appendChild(value);

      const barContainer = document.createElement("div");
      barContainer.className = "probability-bar-container";

      const bar = document.createElement("div");
      bar.className = "probability-bar";

      item.appendChild(info);
      item.appendChild(barContainer);
      barContainer.appendChild(bar);

      labelContainer.appendChild(item);

      // Trigger width animation
      setTimeout(() => {
        bar.style.width = (p.probability * 100) + "%";
      }, 50);
    });
}

async function predict(imgEl) {
  const prediction = await model.predict(imgEl);

  let best = prediction[0];
  for (const p of prediction) {
    if (p.probability > best.probability) best = p;
  }

  const bestProb = best.probability;
  const theta = Number(thetaEl.value);

  showProbabilities(prediction);

  confEl.textContent = (bestProb * 100).toFixed(1) + "%";

  if (bestProb >= theta) {
    predEl.textContent = best.className;
    predEl.className = "ok";
  } else {
    predEl.textContent = "Uncertain / Unknown Class";
    predEl.className = "warn";
  }
}

document.getElementById("file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;

  const img = previewImg;
  img.src = URL.createObjectURL(file);
  img.style.display = "block";

  img.onload = async () => {
    if (!model) return;
    await predict(img);
  };
});

init().catch((err) => {
  console.error(err);
});
