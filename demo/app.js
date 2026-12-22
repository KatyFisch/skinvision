const melanomaOutcomes = { below: 'below', low: 'uncertain', moderate: 'uncertain', high: 'high' };

const melanomaResults = {
  high: {
    title: 'High melanoma score',
    description: 'Other types of lesions can also receive a high score.',
  },
  uncertain: {
    title: 'Uncertain',
  },
  below: {
    title: 'Below the melanoma flag threshold',
    description: 'Melanoma is still possible at this score.',
  },
};

const diagnoses = {
  AKIEC: {
    label: 'actinic keratosis or intraepidermal carcinoma',
    summary:
      'Actinic keratosis is a rough, precancerous patch from sun damage. Intraepidermal carcinoma is cancer confined to the outer layer of the skin.',
  },
  BCC: {
    label: 'basal cell carcinoma',
    summary: 'A common skin cancer that usually grows slowly. It can look like a shiny bump or a flat, scaly patch.',
  },
  BEN_OTH: {
    label: 'another benign growth',
    summary: 'This group includes noncancerous skin growths such as cysts and skin tags.',
  },
  BKL: {
    label: 'a benign keratinocytic lesion',
    summary: 'Noncancerous spots or growths in the outer layer of the skin, such as seborrheic keratoses or sun spots.',
  },
  DF: {
    label: 'dermatofibroma',
    summary: 'A small, firm, noncancerous bump that often forms on the legs and may dimple when pressed from the sides.',
  },
  INF: {
    label: 'an inflammatory or infectious condition',
    summary: 'This group covers skin changes from inflammation and infections such as warts or molluscum contagiosum.',
  },
  MAL_OTH: {
    label: 'another malignant growth',
    summary: 'This group includes several less common cancers that can affect the skin, such as Merkel cell carcinoma.',
  },
  SCCKA: {
    label: 'squamous cell carcinoma or keratoacanthoma',
    summary:
      'Squamous cell carcinoma starts in cells in the skin’s outer layer. Keratoacanthoma is a fast-growing bump that can look similar.',
  },
  VASC: {
    label: 'a vascular lesion or bleeding',
    summary: 'This group includes blood vessel growths such as cherry angiomas and spots caused by bleeding beneath the skin.',
  },
};

const input = /** @type {HTMLInputElement} */ (document.getElementById('file-input'));
const dropzone = document.getElementById('dropzone');
const choose = document.getElementById('choose');
const preview = /** @type {HTMLCanvasElement} */ (document.getElementById('preview'));
const context = preview.getContext('2d', { alpha: false });
const cropFrame = document.getElementById('crop-frame');
const analysisOverlay = document.getElementById('analysis-overlay');
const heatmapOverlay = /** @type {HTMLImageElement} */ (document.getElementById('heatmap-overlay'));
const heatmapControls = document.getElementById('heatmap-controls');
const heatmapToggle = document.getElementById('heatmap-toggle');
const heatmapNote = document.getElementById('heatmap-note');
const lesionPath = document.getElementById('lesion-path');
const maskScanLine = document.getElementById('mask-scan-line');
const cropControls = document.getElementById('crop-controls');
const cropZoom = /** @type {HTMLInputElement} */ (document.getElementById('crop-zoom'));
const cropZoomValue = document.getElementById('crop-zoom-value');
const emptyPhoto = document.getElementById('empty-photo');
const fileRow = document.getElementById('file-row');
const fileName = document.getElementById('file-name');
const error = document.getElementById('upload-error');
const analyze = document.getElementById('analyze');
const analyzeLabel = document.getElementById('analyze-label');
const analyzeIcon = document.getElementById('analyze-icon');
const resultIdle = document.getElementById('result-idle');
const resultLoading = document.getElementById('result-loading');
const analysisPercent = document.getElementById('analysis-percent');
const resultDone = document.getElementById('result-done');
const resultLabel = document.getElementById('result-label');
const resultDescription = document.getElementById('result-description');
const resultSummary = document.getElementById('result-summary');
const analyzedCropNote = document.getElementById('analyzed-crop-note');
const modelStatusMessages = document.querySelectorAll('[data-model-status]');
const modelHints = {
  loading: 'The model is starting',
  downloading: 'Wait for the model download to finish',
  access_required: 'Model download needs Hugging Face access',
  download_failed: 'Model download failed',
  load_failed: 'The model couldn’t start. Check the terminal.',
  ready: '',
};

let photo;
let selectedSample;
let selection = 0;
let crop;
let analyzedCrop;
let drag;
let request;
let heatmapUrl;
let modelStatus = 'loading';

function showError(message = '') {
  error.textContent = message;
  error.hidden = !message;
}

function updateAnalyzeAvailability(busy) {
  analyze.setAttribute('aria-disabled', String(!photo || busy || modelStatus !== 'ready'));
  analyze.title = busy ? 'Analysis is running' : photo ? modelHints[modelStatus] : 'Choose a photo first';
}

async function checkModelStatus() {
  try {
    const response = await fetch('/api/model-status');
    if (response.ok) {
      const { status } = await response.json();
      if (status !== modelStatus) {
        modelStatus = status;
        for (const message of modelStatusMessages) {
          message.toggleAttribute('hidden', message.getAttribute('data-model-status') !== status);
        }
        updateAnalyzeAvailability(Boolean(request));
      }
    }
  } catch {
    // Keep checking while the local server is temporarily unreachable.
  }
  if (modelStatus === 'loading' || modelStatus === 'downloading') setTimeout(checkModelStatus, 1000);
}

function showResult(state) {
  const busy = state === 'segmenting' || state === 'classifying';
  resultLoading.classList.remove('is-fading');
  resultIdle.hidden = state !== 'idle';
  resultLoading.hidden = !busy;
  resultDone.hidden = state !== 'done';
  analysisPercent.hidden = state !== 'classifying';
  updateAnalyzeAvailability(busy);
  analyzeLabel.textContent = busy ? 'Analyzing…' : 'Analyze photo';
  analyzeIcon.hidden = busy;
}

function setHeatmapVisible(visible) {
  heatmapToggle.setAttribute('aria-pressed', String(visible));
  heatmapOverlay.hidden = !visible;
  cropFrame.classList.toggle('has-heatmap', visible);
}

heatmapToggle.addEventListener('click', () => setHeatmapVisible(heatmapOverlay.hidden));

function predictionCopy(data) {
  if (data.analysis_input === 'original_photo' || data.research_prediction === null) {
    return { title: 'Lesion not detected', description: 'Frame the whole lesion and try again.' };
  }

  const diagnosis = data.research_prediction;
  if (['MEL_OR_NV', 'MEL_OR_REST'].includes(data.route) && Object.hasOwn(melanomaOutcomes, data.melanoma_score_band)) {
    const outcome = melanomaOutcomes[data.melanoma_score_band];
    return { ...melanomaResults[outcome], outcome };
  }
  if (data.route === 'OTHER' && diagnosis === 'NV') {
    // Moles and melanomas are the hardest pair to tell apart, so a mole result keeps the warning first.
    return { title: melanomaResults.below.title, description: `The model suggests a mole (nevus). ${melanomaResults.below.description}` };
  }
  if (data.route === 'OTHER' && Object.hasOwn(diagnoses, diagnosis)) {
    const { label, summary } = diagnoses[diagnosis];
    // The melanoma screen scores every photo, so an unflagged photo also has a melanoma score.
    const screened = data.melanoma_score_band === 'below';
    const note = screened ? ' Its melanoma score is below the flag threshold. Melanoma is still possible.' : '';
    return { title: 'Possible diagnosis', description: `The model suggests ${label}.${note}`, summary };
  }
  return { title: 'Result unavailable', description: 'Try analyzing the photo again.' };
}

function showPrediction(data) {
  if (Number.isFinite(data.melanoma_score)) {
    console.info('[SkinVision] Raw melanoma score:', data.melanoma_score, {
      band: data.melanoma_score_band,
      input: data.analysis_input,
    });
  } else if (Number.isFinite(data.diagnosis_score)) {
    console.info('[SkinVision] Raw diagnosis score:', data.research_prediction, data.diagnosis_score);
  }

  if (data.heatmap) {
    const png = Uint8Array.from(atob(data.heatmap), (character) => character.charCodeAt(0));
    heatmapUrl = URL.createObjectURL(new Blob([png], { type: 'image/png' }));
    heatmapOverlay.src = heatmapUrl;
    const target = data.research_prediction === 'MEL' ? 'Melanoma' : data.research_prediction === 'NV' ? 'Nevus' : 'Model';
    heatmapToggle.textContent = `${target} heatmap`;
    heatmapControls.hidden = false;
    setHeatmapVisible(true);
  } else if (data.heatmap === null) {
    heatmapNote.textContent = 'No visible heatmap signal inside the lesion outline';
    heatmapNote.hidden = false;
  }
  const { title, description = '', summary, outcome } = predictionCopy(data);
  resultDone.dataset.outcome = outcome ?? '';
  resultLabel.textContent = title;
  resultDescription.textContent = description;
  resultDescription.hidden = !description;
  resultSummary.textContent = summary ?? '';
  resultSummary.hidden = !summary;
  showResult('done');
}

function clearAnalysisPreview() {
  cropFrame.classList.remove('is-segmenting', 'has-outline');
  analyzedCrop = undefined;
  analysisOverlay.removeAttribute('style');
  analyzedCropNote.hidden = true;
  lesionPath.removeAttribute('d');
  setHeatmapVisible(false);
  heatmapControls.hidden = true;
  heatmapNote.hidden = true;
  heatmapOverlay.removeAttribute('src');
  if (heatmapUrl) URL.revokeObjectURL(heatmapUrl);
  heatmapUrl = undefined;
}

function clearAnalysis() {
  request?.abort();
  request = undefined;
  clearAnalysisPreview();
  showError();
  showResult('idle');
}

/** @param {HTMLImageElement} [image] @param {string} [filename] @param {HTMLButtonElement} [sample] */
function showPhoto(image, filename = '', sample) {
  endDrag();
  selectedSample?.setAttribute('aria-pressed', 'false');
  selectedSample = sample;
  selectedSample?.setAttribute('aria-pressed', 'true');
  photo = image;
  cropFrame.hidden = !image;
  cropControls.hidden = !image;
  dropzone.classList.toggle('has-photo', Boolean(image));
  emptyPhoto.hidden = Boolean(image);
  fileRow.hidden = !image;
  fileName.textContent = filename;
  clearAnalysis();
  if (image) {
    resetCrop();
  } else {
    context.clearRect(0, 0, preview.width, preview.height);
  }
}

async function setPhoto(file) {
  const current = ++selection;
  if (!file) {
    showPhoto(undefined);
    return;
  }
  if (!['image/jpeg', 'image/png', ''].includes(file.type)) {
    showError('Choose a JPEG or PNG photo.');
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    showError('Choose a photo under 20 MB.');
    return;
  }

  const url = URL.createObjectURL(file);
  const image = new Image();
  try {
    const header = new DataView(await file.slice(0, 8).arrayBuffer());
    const jpeg = header.byteLength >= 3 && header.getUint16(0) === 0xffd8 && header.getUint8(2) === 0xff;
    const png = header.byteLength === 8 && header.getUint32(0) === 0x89504e47 && header.getUint32(4) === 0x0d0a1a0a;
    if (!jpeg && !png) throw new Error('Unsupported image format');
    image.src = url;
    await image.decode();
    if (current !== selection) return;
    const choosing = document.activeElement === choose;
    showPhoto(image, file.name || 'Pasted photo');
    if (choosing) preview.focus();
  } catch {
    if (current === selection) showError('This photo could not be opened. Try another JPEG or PNG.');
  } finally {
    URL.revokeObjectURL(url);
  }
}

function drawCrop() {
  const ratio = preview.width / preview.height;
  const scale = cropZoom.valueAsNumber / 100;
  crop.width = Math.min(photo.naturalWidth, photo.naturalHeight * ratio) / scale;
  crop.height = crop.width / ratio;
  const halfWidth = crop.width / 2;
  const halfHeight = crop.height / 2;
  crop.x = Math.max(halfWidth, Math.min(crop.x, photo.naturalWidth - halfWidth));
  crop.y = Math.max(halfHeight, Math.min(crop.y, photo.naturalHeight - halfHeight));

  context.clearRect(0, 0, preview.width, preview.height);
  context.imageSmoothingQuality = 'high';
  context.drawImage(photo, crop.x - halfWidth, crop.y - halfHeight, crop.width, crop.height, 0, 0, preview.width, preview.height);

  if (analyzedCrop) {
    // Map the analyzed crop into the current preview.
    const zoom = analyzedCrop.width / crop.width;
    const left = (analyzedCrop.x - crop.x) / crop.width + (1 - zoom) / 2;
    const top = (analyzedCrop.y - crop.y) / crop.height + (1 - zoom) / 2;
    const size = `${zoom * 100}%`;
    analysisOverlay.style.left = `${left * 100}%`;
    analysisOverlay.style.top = `${top * 100}%`;
    analysisOverlay.style.width = size;
    analysisOverlay.style.height = size;
    analyzedCropNote.hidden = zoom === 1 && left === 0 && top === 0;
  }
}

function refreshCrop() {
  const zoom = `${cropZoom.value}%`;
  cropZoomValue.textContent = zoom;
  cropZoom.setAttribute('aria-valuetext', zoom);
  drawCrop();
}

function resetCrop() {
  cropZoom.value = '100';
  crop = { x: photo.naturalWidth / 2, y: photo.naturalHeight / 2 };
  refreshCrop();
}

function panCrop(x, y) {
  crop.x += x * crop.width;
  crop.y += y * crop.height;
  drawCrop();
}

function endDrag() {
  if (!drag) return;
  if (preview.hasPointerCapture(drag.id)) preview.releasePointerCapture(drag.id);
  drag = undefined;
  cropFrame.classList.remove('is-panning');
}

cropZoom.addEventListener('input', refreshCrop);
document.querySelector('#reset-crop').addEventListener('click', resetCrop);
preview.addEventListener('pointerdown', (event) => {
  if (!photo || drag || event.button !== 0) return;
  preview.setPointerCapture(event.pointerId);
  drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
  cropFrame.classList.add('is-panning');
});
preview.addEventListener('pointermove', (event) => {
  if (drag?.id !== event.pointerId) return;
  const bounds = preview.getBoundingClientRect();
  panCrop((drag.x - event.clientX) / bounds.width, (drag.y - event.clientY) / bounds.height);
  drag.x = event.clientX;
  drag.y = event.clientY;
});
preview.addEventListener('lostpointercapture', endDrag);
preview.addEventListener('keydown', (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  const directions = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
  if (!Object.hasOwn(directions, event.key)) return;
  const [x, y] = directions[event.key];
  event.preventDefault();
  panCrop(0.04 * x, 0.04 * y);
});

dropzone.addEventListener('click', () => {
  if (!photo) input.click();
});
document.querySelector('#replace').addEventListener('click', () => input.click());
document.querySelector('#remove').addEventListener('click', () => {
  setPhoto(undefined);
  choose.focus();
});
input.addEventListener('change', () => {
  if (input.files.length) setPhoto(input.files[0]);
  input.value = '';
});
dropzone.addEventListener('dragover', (event) => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  dropzone.classList.add('is-dragging');
});
dropzone.addEventListener('dragleave', (event) => {
  if (!(event.relatedTarget instanceof Node) || !dropzone.contains(event.relatedTarget)) {
    dropzone.classList.remove('is-dragging');
  }
});
dropzone.addEventListener('drop', (event) => {
  event.preventDefault();
  dropzone.classList.remove('is-dragging');
  if (event.dataTransfer.files.length) setPhoto(event.dataTransfer.files[0]);
});
document.addEventListener('paste', (event) => {
  const image = Array.from(event.clipboardData.files).find((file) => file.type.startsWith('image/'));
  if (!image) return;
  event.preventDefault();
  setPhoto(image);
});

async function loadSampleGallery() {
  let samples;
  try {
    const response = await fetch('/api/samples');
    if (!response.ok) return;
    samples = await response.json();
  } catch {
    return;
  }
  if (!samples.length) return;

  const grid = document.getElementById('sample-grid');
  const credits = document.getElementById('sample-credits');
  for (const sample of samples) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'button sample-photo';
    button.setAttribute('aria-pressed', 'false');

    const thumbnail = new Image();
    thumbnail.alt = '';
    thumbnail.src = sample.url;
    const caption = document.createElement('span');
    caption.textContent = sample.title;
    button.append(thumbnail, caption);
    button.addEventListener('click', async () => {
      const current = ++selection;
      try {
        await thumbnail.decode();
        if (current !== selection) return;
        showPhoto(thumbnail, sample.title, button);
        if (document.activeElement === button) preview.focus();
      } catch {
        if (current === selection) showError('This sample could not be opened. Choose another photo.');
      }
    });
    grid.append(button);

    const credit = document.createElement('li');
    const source = document.createElement('a');
    source.href = sample.source;
    source.target = '_blank';
    source.rel = 'noopener noreferrer';
    source.textContent = sample.title;
    credit.append(source, ` · ${sample.credit} · ${sample.license} · cropped`);
    credits.append(credit);
  }
  document.getElementById('sample-gallery').hidden = false;
}

checkModelStatus();
loadSampleGallery();

/** @param {ReadableStream<Uint8Array>} body */
async function* analysisEvents(body) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let tail = '';
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) return;
      const lines = (tail + decoder.decode(value, { stream: true })).split('\n');
      tail = lines.pop();
      for (const line of lines) yield JSON.parse(line);
    }
  } finally {
    reader.releaseLock();
  }
}

function finishAnimations(element) {
  return Promise.allSettled(element.getAnimations().map((animation) => animation.finished));
}

async function revealOutline(path, pending, scanFinished) {
  await scanFinished;
  if (request !== pending) return;
  cropFrame.classList.remove('is-segmenting');
  if (!path) return;
  lesionPath.setAttribute('d', path);
  cropFrame.classList.add('has-outline');
  await finishAnimations(lesionPath);
}

analyze.addEventListener('click', async () => {
  if (!photo || request || modelStatus !== 'ready') return;
  const pending = new AbortController();
  request = pending;
  showError();
  clearAnalysisPreview();
  analyzedCrop = { ...crop };
  cropFrame.classList.add('is-segmenting');
  showResult('segmenting');
  const scanFinished = finishAnimations(maskScanLine);
  let countFinished;

  try {
    /** @type {Blob | null} */
    const croppedPhoto = await new Promise((resolve) => preview.toBlob(resolve, 'image/png'));
    if (request !== pending) return;
    if (!croppedPhoto) throw new Error('The crop could not be prepared. Try again.');
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream', Accept: 'application/x-ndjson' },
      body: croppedPhoto,
      signal: pending.signal,
    });
    if (request !== pending) return;
    if (!response.ok) throw new Error((await response.json()).error);

    for await (const data of analysisEvents(response.body)) {
      if (request !== pending) return;
      if (data.error) throw new Error(data.error);
      if (typeof data.outline === 'string') {
        await revealOutline(data.outline, pending, scanFinished);
        if (request !== pending) return;
        showResult('classifying');
        countFinished = finishAnimations(analysisPercent);
        continue;
      }

      await countFinished;
      if (request !== pending) return;
      resultLoading.classList.add('is-fading');
      await finishAnimations(resultLoading);
      if (request !== pending) return;
      showPrediction(data);
      return;
    }
    throw new Error('Analysis ended early. Try again.');
  } catch (cause) {
    if (request !== pending) return;
    clearAnalysis();
    showError(cause instanceof TypeError ? 'Could not reach the demo. Check that it is running and try again.' : cause.message);
  } finally {
    if (request === pending) request = undefined;
  }
});
