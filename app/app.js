const URL_MODEL = "../model/";
let model;

const predEl = document.getElementById("pred");
const confEl = document.getElementById("conf");
const labelContainer = document.getElementById("label-container");
const thetaEl = document.getElementById("theta");
const thetaValEl = document.getElementById("thetaVal");
const previewImg = document.getElementById("preview");
const datasetGallery = document.getElementById("dataset-gallery");

// Update threshold display
thetaEl.addEventListener("input", () => {
  thetaValEl.textContent = Number(thetaEl.value).toFixed(2);
});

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
    const response = await fetch("dataset_manifest.json");
    const data = await response.json();
    const { categories, base_path } = data;

    datasetGallery.innerHTML = "";
    categories.forEach(category => {
      category.samples.forEach(sample => {
        const imgPath = `${base_path}${category.folder}/${sample}`;
        const thumb = document.createElement("img");
        thumb.src = imgPath;
        thumb.className = "gallery-thumb";
        thumb.title = `${category.name}: ${sample}`;
        thumb.onclick = () => selectFromDataset(imgPath);
        datasetGallery.appendChild(thumb);
      });
    });
  } catch (err) {
    console.error("Error loading dataset library:", err);
    datasetGallery.innerHTML = "<p class='small' style='color: red;'>Error loading library.</p>";
  }
}

async function selectFromDataset(imgPath) {
  previewImg.src = imgPath;
  previewImg.style.display = "block";

  // Wait for image to load before predicting
  previewImg.onload = async () => {
    if (!model) return;
    await predict(previewImg);
  };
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
