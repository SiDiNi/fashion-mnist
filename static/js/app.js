(() => {
  "use strict";

  const MAX_BYTES = 10 * 1024 * 1024;
  const ALLOWED_TYPES = new Set([
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/bmp",
  ]);

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const dropzoneEmpty = document.getElementById("dropzoneEmpty");
  const dropzonePreview = document.getElementById("dropzonePreview");
  const previewImage = document.getElementById("previewImage");
  const fileName = document.getElementById("fileName");
  const removeButton = document.getElementById("removeButton");
  const predictButton = document.getElementById("predictButton");
  const resetButton = document.getElementById("resetButton");
  const resultStatus = document.getElementById("resultStatus");
  const resultEmpty = document.getElementById("resultEmpty");
  const resultLoading = document.getElementById("resultLoading");
  const resultContent = document.getElementById("resultContent");
  const errorBox = document.getElementById("errorBox");
  const errorText = document.getElementById("errorText");
  const predictionEmoji = document.getElementById("predictionEmoji");
  const predictionLabel = document.getElementById("predictionLabel");
  const predictionEn = document.getElementById("predictionEn");
  const predictionConfidence = document.getElementById("predictionConfidence");
  const confidenceBar = document.getElementById("confidenceBar");
  const processedImage = document.getElementById("processedImage");
  const processedInfo = document.getElementById("processedInfo");
  const top3List = document.getElementById("top3List");
  const probabilityList = document.getElementById("probabilityList");
  const metaRow = document.getElementById("metaRow");
  const samples = document.querySelectorAll(".sample");

  let selectedFile = null;
  let previewUrl = null;
  let activeSample = null;
  let requestNumber = 0;

  function formatPercent(value) {
    const percent = Number(value) * 100;
    if (percent > 0 && percent < 0.1) return "<0.1%";
    return `${percent.toFixed(1)}%`;
  }

  function setStatus(text, modifier = "") {
    resultStatus.textContent = text;
    resultStatus.className = "result-status";
    if (modifier) resultStatus.classList.add(modifier);
  }

  function setFile(file) {
    if (!file) return;

    const type = file.type || "";
    const extension = (file.name || "").split(".").pop().toLowerCase();
    const extensionOk = ["png", "jpg", "jpeg", "webp", "bmp"].includes(extension);
    if (!ALLOWED_TYPES.has(type) && !extensionOk) {
      showError("Это не похоже на изображение. Поддерживаются PNG, JPG, WEBP и BMP.");
      return;
    }
    if (file.size > MAX_BYTES) {
      showError("Файл больше 10 МБ. Выберите изображение поменьше.");
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    selectedFile = file;

    previewImage.src = previewUrl;
    fileName.textContent = file.name || "изображение";
    dropzoneEmpty.hidden = true;
    dropzonePreview.hidden = false;
    predictButton.disabled = false;

    resultEmpty.hidden = false;
    resultContent.hidden = true;
    resultLoading.hidden = true;
    errorBox.hidden = true;
    setStatus("ожидание");

    clearActiveSample();
  }

  function clearActiveSample() {
    if (activeSample) {
      activeSample.classList.remove("is-active");
      activeSample = null;
    }
  }

  function reset() {
    requestNumber += 1;
    selectedFile = null;
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    fileInput.value = "";
    previewImage.removeAttribute("src");
    dropzonePreview.hidden = true;
    dropzoneEmpty.hidden = false;
    predictButton.disabled = true;
    resultEmpty.hidden = false;
    resultLoading.hidden = true;
    resultContent.hidden = true;
    errorBox.hidden = true;
    confidenceBar.style.width = "0%";
    setStatus("ожидание");
    clearActiveSample();
  }

  function setLoading(isLoading) {
    predictButton.disabled = isLoading || !selectedFile;
    predictButton.querySelector("span").textContent = isLoading
      ? "Анализируем…"
      : "Распознать одежду";
    resultLoading.hidden = !isLoading;
    if (isLoading) {
      resultEmpty.hidden = true;
      resultContent.hidden = true;
      errorBox.hidden = true;
      setStatus("анализ", "is-working");
    }
  }

  function showError(message) {
    setStatus("ошибка", "is-error");
    resultLoading.hidden = true;
    errorText.textContent = message;
    errorBox.hidden = false;
    resultEmpty.hidden = false;
    resultContent.hidden = true;
    predictButton.disabled = !selectedFile;
    predictButton.querySelector("span").textContent = "Распознать одежду";
  }

  function makeTop3Item(item, index) {
    const row = document.createElement("div");
    row.className = "top3-item";

    const rank = document.createElement("span");
    rank.className = "top3-item__rank";
    rank.textContent = `0${index + 1}`;

    const body = document.createElement("div");
    body.className = "top3-item__body";

    const label = document.createElement("div");
    label.className = "top3-item__label";
    const labelText = document.createElement("span");
    labelText.textContent = item.label_ru;
    const percent = document.createElement("span");
    percent.textContent = formatPercent(item.probability);
    label.append(labelText, percent);

    const track = document.createElement("div");
    track.className = "top3-item__track";
    const fill = document.createElement("span");
    fill.style.width = "0%";
    track.append(fill);

    body.append(label, track);

    const emoji = document.createElement("span");
    emoji.className = "top3-item__score";
    emoji.textContent = item.emoji;

    row.append(rank, body, emoji);
    requestAnimationFrame(() => {
      fill.style.width = `${Math.max(1.5, Number(item.probability) * 100)}%`;
    });
    return row;
  }

  function makeProbabilityRow(item) {
    const row = document.createElement("div");
    row.className = "prob-row";

    const label = document.createElement("span");
    label.className = "prob-row__label";
    label.textContent = `${item.emoji} ${item.label_ru}`;

    const track = document.createElement("div");
    track.className = "prob-row__track";
    const fill = document.createElement("span");
    fill.style.width = `${Math.max(0.8, Number(item.probability) * 100)}%`;
    track.append(fill);

    const value = document.createElement("span");
    value.className = "prob-row__value";
    value.textContent = formatPercent(item.probability);

    row.append(label, track, value);
    return row;
  }

  function makeMetaChip(text) {
    const chip = document.createElement("span");
    chip.className = "meta-chip";
    chip.textContent = text;
    return chip;
  }

  function renderResult(data) {
    setStatus("готово", "is-ready");
    resultLoading.hidden = true;
    resultEmpty.hidden = true;
    errorBox.hidden = true;
    resultContent.hidden = false;

    predictionEmoji.textContent = data.emoji;
    predictionLabel.textContent = data.label_ru;
    predictionEn.textContent = data.label_en;
    predictionConfidence.textContent = formatPercent(data.confidence);
    confidenceBar.style.width = "0%";
    requestAnimationFrame(() => {
      confidenceBar.style.width = `${Math.max(1.5, data.confidence * 100)}%`;
    });

    processedImage.src = data.processed_image;
    const source = data.preprocessing;
    processedInfo.textContent = `28 × 28 · ${source.cropped ? "обрезано по предмету" : "без обрезки"}`;

    top3List.replaceChildren(...data.top3.map(makeTop3Item));
    probabilityList.replaceChildren(...data.probabilities.map(makeProbabilityRow));

    metaRow.replaceChildren(
      makeMetaChip(`файл: ${data.filename}`),
      makeMetaChip(`инверсия: ${source.inverted ? "да" : "нет"}`),
      makeMetaChip(`предмет: ${Math.round(source.foreground_ratio * 100)}% кадра`),
      makeMetaChip(`инференс: ${data.inference_ms} мс`),
      makeMetaChip(data.device.toUpperCase())
    );
  }

  async function predict() {
    if (!selectedFile) return;

    const currentRequest = ++requestNumber;
    setLoading(true);

    const formData = new FormData();
    formData.append("image", selectedFile, selectedFile.name || "image.png");

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });
      const data = await response.json().catch(() => ({}));
      if (currentRequest !== requestNumber) return;

      if (!response.ok || !data.ok) {
        showError(data.error || `Ошибка сервера (${response.status}).`);
        return;
      }
      renderResult(data);
    } catch (error) {
      if (currentRequest !== requestNumber) return;
      showError("Сервер недоступен. Проверьте, что запущен python app.py.");
    } finally {
      if (currentRequest === requestNumber) setLoading(false);
    }
  }

  dropzone.addEventListener("click", (event) => {
    if (event.target.closest("#removeButton")) return;
    fileInput.click();
  });

  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => {
    setFile(fileInput.files && fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((name) => {
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragging");
    });
  });

  ["dragleave", "drop"].forEach((name) => {
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragging");
    });
  });

  dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files && event.dataTransfer.files[0];
    setFile(file);
  });

  removeButton.addEventListener("click", (event) => {
    event.stopPropagation();
    reset();
  });

  predictButton.addEventListener("click", predict);
  resetButton.addEventListener("click", reset);

  samples.forEach((sample) => {
    sample.addEventListener("click", async () => {
      try {
        const response = await fetch(sample.dataset.src);
        if (!response.ok) throw new Error("sample");
        const blob = await response.blob();
        const file = new File([blob], sample.dataset.name, { type: "image/png" });
        setFile(file);
        activeSample = sample;
        sample.classList.add("is-active");
      } catch (error) {
        showError("Не удалось загрузить пример. Попробуйте выбрать файл вручную.");
      }
    });
  });

  document.addEventListener("paste", (event) => {
    const items = event.clipboardData && event.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          setFile(file);
          event.preventDefault();
        }
        return;
      }
    }
  });
})();
