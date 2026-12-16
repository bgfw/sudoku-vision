// Sudoku Vision: browser-side logic, written in plain JavaScript.
// Tailwind classes used here are picked up by the CLI's source scan.

// ---- Tabs --------------------------------------------------------------------
const tabs = {
  study: document.getElementById("tab-study"),
  scan: document.getElementById("tab-scan"),
  type: document.getElementById("tab-type"),
  about: document.getElementById("tab-about"),
};
const panels = {
  study: document.getElementById("panel-study"),
  scan: document.getElementById("panel-scan"),
  type: document.getElementById("panel-type"),
  about: document.getElementById("panel-about"),
};

const ACTIVE_TAB = "rounded-lg bg-amber-400 px-4 py-2 text-sm font-semibold text-zinc-950";
const IDLE_TAB = "rounded-lg px-4 py-2 text-sm font-medium text-zinc-400 hover:text-zinc-200";

function setMode(mode) {
  if (mode === "study") showStudyStep(studyIndex);
  if (mode !== "study" && location.hash === "#case-study") history.replaceState(null, "", location.pathname + location.search);
  for (const [name, tab] of Object.entries(tabs)) {
    const active = name === mode;
    tab.setAttribute("aria-selected", String(active));
    tab.className = active ? ACTIVE_TAB : IDLE_TAB;
    panels[name].hidden = !active;
  }
}

tabs.scan.addEventListener("click", () => setMode("scan"));
tabs.study.addEventListener("click", () => setMode("study"));
tabs.type.addEventListener("click", () => setMode("type"));
tabs.about.addEventListener("click", () => setMode("about"));
document.querySelectorAll("[data-goto='type']").forEach((link) => {
  link.addEventListener("click", () => setMode("type"));
});

// ---- Shared grid helpers -----------------------------------------------------
const EXAMPLE_PUZZLE =
  "53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79";

function boxBorderClasses(index) {
  const row = Math.floor(index / 9);
  const column = index % 9;
  const thickRight = column === 2 || column === 5 ? "border-r-2 border-r-zinc-600" : "";
  const thickBottom = row === 2 || row === 5 ? "border-b-2 border-b-zinc-600" : "";
  return `${thickRight} ${thickBottom}`;
}

function buildEditableGrid(container, sizeClass) {
  const cells = [];
  container.replaceChildren();
  for (let index = 0; index < 81; index++) {
    const input = document.createElement("input");
    input.type = "text";
    input.maxLength = 1;
    input.inputMode = "numeric";
    input.autocomplete = "off";
    input.setAttribute("aria-label", `row ${Math.floor(index / 9) + 1}, column ${(index % 9) + 1}`);
    input.className = [
      sizeClass,
      "bg-transparent text-center font-medium text-zinc-100 outline-none",
      "border border-zinc-700/70",
      boxBorderClasses(index),
      "focus:bg-amber-400/10 focus:text-amber-200",
    ].join(" ");
    input.addEventListener("input", () => {
      if (input.value !== "" && !/^[1-9]$/.test(input.value)) {
        input.value = "";
        return;
      }
      if (input.value !== "" && index < 80) {
        cells[index + 1].focus();
      }
    });
    input.addEventListener("keydown", (event) => {
      const moves = {
        ArrowLeft: index % 9 > 0 ? index - 1 : null,
        ArrowRight: index % 9 < 8 ? index + 1 : null,
        ArrowUp: index >= 9 ? index - 9 : null,
        ArrowDown: index < 72 ? index + 9 : null,
      };
      if (event.key in moves && moves[event.key] !== null) {
        event.preventDefault();
        cells[moves[event.key]].focus();
      }
    });
    container.append(input);
    cells.push(input);
  }
  return cells;
}

function renderSolutionGrid(container, puzzleText, solutionText, sizeClass) {
  container.replaceChildren();
  if (!solutionText) {
    return;
  }
  for (let index = 0; index < 81; index++) {
    const cell = document.createElement("div");
    const wasGiven = puzzleText[index] !== ".";
    const value = solutionText[index];
    cell.textContent = value === "." ? "" : value;
    cell.className = [
      "flex items-center justify-center",
      sizeClass,
      "border border-zinc-700/70",
      boxBorderClasses(index),
      wasGiven ? "font-bold text-zinc-50" : "font-medium text-amber-300",
    ].join(" ");
    container.append(cell);
  }
}

function badge(text, kind) {
  const el = document.createElement("span");
  const styles = {
    good: "bg-emerald-400/10 text-emerald-300 ring-emerald-400/30",
    warn: "bg-amber-400/10 text-amber-300 ring-amber-400/30",
    bad: "bg-red-400/10 text-red-300 ring-red-400/30",
    info: "bg-zinc-800 text-zinc-300 ring-white/10",
  };
  el.className = `rounded-full px-3 py-1 text-xs font-medium ring-1 ${styles[kind] || styles.info}`;
  el.textContent = text;
  return el;
}

// ---- Type Mode ---------------------------------------------------------------
const inputGrid = document.getElementById("input-grid");
const inputs = buildEditableGrid(inputGrid, "size-10 text-lg");
const solutionGrid = document.getElementById("solution-grid");

async function solveTyped() {
  const puzzle = inputs.map((input) => (input.value === "" ? "." : input.value)).join("");
  const solveButton = document.getElementById("solve-button");
  solveButton.disabled = true;
  solveButton.textContent = "Solving...";

  try {
    const response = await fetch("/api/solve-text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ puzzle }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || `the server answered ${response.status}`);
    }
    renderTypeResult(puzzle, data);
  } catch (error) {
    renderTypeFailure(error.message);
  } finally {
    solveButton.disabled = false;
    solveButton.textContent = "Solve";
  }
}

function renderTypeResult(puzzleText, data) {
  document.getElementById("result-empty").hidden = true;
  document.getElementById("result-content").hidden = false;

  const badges = document.getElementById("result-badges");
  badges.replaceChildren();
  const errorLine = document.getElementById("result-error");
  errorLine.hidden = true;

  if (data.solved) {
    badges.append(
      badge(data.unique ? "unique solution" : `${data.solution_count} solutions`, data.unique ? "good" : "warn"),
      badge(`${data.givens} clues`, "good"),
    );
    renderSolutionGrid(solutionGrid, puzzleText, data.solution, "size-10 text-lg");
    document.getElementById("result-stats").textContent =
      `solved in ${data.time_ms.toFixed(2)} ms` +
      (data.unique ? "" : " — the clues allow several completions; showing one");
  } else {
    badges.append(badge("no solution", "bad"));
    errorLine.textContent = data.error || "these clues contradict each other";
    errorLine.hidden = false;
    solutionGrid.replaceChildren();
    document.getElementById("result-stats").textContent = "";
  }
}

function renderTypeFailure(message) {
  document.getElementById("result-empty").hidden = true;
  document.getElementById("result-content").hidden = false;
  const badges = document.getElementById("result-badges");
  badges.replaceChildren();
  badges.append(badge("bad request", "bad"));
  const errorLine = document.getElementById("result-error");
  errorLine.textContent = message;
  errorLine.hidden = false;
  solutionGrid.replaceChildren();
  document.getElementById("result-stats").textContent = "";
}

document.getElementById("solve-button").addEventListener("click", solveTyped);

document.getElementById("example-button").addEventListener("click", () => {
  for (let index = 0; index < 81; index++) {
    inputs[index].value = EXAMPLE_PUZZLE[index] === "." ? "" : EXAMPLE_PUZZLE[index];
  }
});

document.getElementById("random-type-button").addEventListener("click", async () => {
  const button = document.getElementById("random-type-button");
  button.disabled = true;
  button.textContent = "Generating...";
  try {
    const response = await fetch("/api/random-sample?preset=clean");
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "could not generate puzzle");
    }
    for (let index = 0; index < 81; index++) {
      inputs[index].value = data.puzzle[index] === "." ? "" : data.puzzle[index];
    }
    await solveTyped();
  } catch (error) {
    renderTypeFailure(error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Random";
  }
});

document.getElementById("clear-button").addEventListener("click", () => {
  inputs.forEach((input) => (input.value = ""));
  inputs[0].focus();
});

// ---- Scan Mode ---------------------------------------------------------------
const STAGE_CAPTIONS = {
  photo: "Original uploaded photo. Drag corners if the grid alignment needs manual correction.",
  binary: "Adaptive threshold mask (Bradley/Wellner): ink separated from local lighting gradients.",
  lines: "Warped grid with detected horizontal and vertical grid-line bands highlighted in amber.",
  warped: "Perspective-rectified 450x450 top-down grid via 3x3 homography inverse warp.",
  cells_view: "Extracted cell classifications: green frames are confident reads; amber are uncertain.",
  overlay: "Final solved digits projected back onto the original photo through the inverse perspective.",
};

const scanState = {
  fileBlob: null,
  photoUrl: null,
  expectedMeta: null, // { preset, seed, puzzle, expected_solution } when generated randomly
  response: null,
  activeStage: "overlay",
  showCorners: false,
  corners: null, // [[x, y], [x, y], [x, y], [x, y]] in original photo pixels
};

const scanClueGridEl = document.getElementById("scan-clue-grid");
const scanClueInputs = buildEditableGrid(scanClueGridEl, "size-8 text-sm");
const scanSolutionGridEl = document.getElementById("scan-solution-grid");
const stageImageEl = document.getElementById("stage-image");
const cornerLayerEl = document.getElementById("corner-layer");
const toggleCornersBtn = document.getElementById("toggle-corners-button");
const rerunCornersBtn = document.getElementById("rerun-corners-button");
const scanErrorEl = document.getElementById("scan-error");

function showScanError(message) {
  scanErrorEl.textContent = message;
  scanErrorEl.hidden = !message;
}

function base64ToBlob(b64, mimeType) {
  const bytes = atob(b64);
  const arr = new Uint8Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) {
    arr[i] = bytes.charCodeAt(i);
  }
  return new Blob([arr], { type: mimeType });
}

async function runScan(cornersOverride = null) {
  if (!scanState.fileBlob) {
    return;
  }
  showScanError("");
  const dropHint = document.getElementById("drop-hint");
  dropHint.textContent = "Processing photo through vision pipeline...";

  const formData = new FormData();
  formData.append("image", scanState.fileBlob, "puzzle.png");
  if (cornersOverride) {
    formData.append("corners", JSON.stringify(cornersOverride));
  }

  try {
    const response = await fetch("/api/solve", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || `server returned ${response.status}`);
    }
    scanState.response = data;
    scanState.corners = data.corners.map((c) => [c[0], c[1]]);
    const needsManual =
      data.interpretation.status === "inconsistent" || data.interpretation.status === "ambiguous";
    scanState.showCorners = needsManual;
    scanState.activeStage = needsManual ? "photo" : "overlay";

    document.getElementById("scan-empty").hidden = true;
    document.getElementById("scan-workspace").hidden = false;
    renderScanOutput();
  } catch (error) {
    showScanError(error.message);
  } finally {
    dropHint.textContent = "PNG or JPEG up to 10 MB — processed locally in Rust";
  }
}

function renderScanOutput() {
  const data = scanState.response;
  if (!data) {
    return;
  }

  // Stage strip & image
  setActiveStage(scanState.activeStage);

  // Badges & interpretation message
  const badges = document.getElementById("scan-badges");
  badges.replaceChildren();
  const status = data.interpretation.status;
  if (status === "clean") {
    badges.append(badge("clean reading", "good"));
  } else if (status === "repaired") {
    badges.append(badge(`repaired (${data.interpretation.dropped} dropped)`, "warn"));
  } else if (status === "ambiguous") {
    badges.append(badge("ambiguous clues", "warn"));
  } else {
    badges.append(badge("inconsistent", "bad"));
  }

  const clueCount = [...data.board].filter((ch) => ch !== ".").length;
  badges.append(
    badge(`${clueCount} clues`, "info"),
    badge(`grid ${(data.grid_score * 100).toFixed(0)}%`, "info"),
  );

  if (scanState.expectedMeta) {
    badges.append(badge(`preset: ${scanState.expectedMeta.preset}`, "info"));
    if (data.solution && data.solution === scanState.expectedMeta.expected_solution) {
      badges.append(badge("verified ground-truth match", "good"));
    }
  }

  const msgEl = document.getElementById("scan-message");
  if (status === "clean") {
    msgEl.textContent = "All recognized digits agree with Sudoku rules and yield a unique solution.";
  } else if (status === "repaired") {
    msgEl.textContent = `Dropped ${data.interpretation.dropped} low-confidence reading(s); the solver recovered their true digits.`;
  } else if (status === "ambiguous") {
    msgEl.textContent = "Clues do not conflict, but missing digits leave multiple solutions. Fill missing clues or adjust corners.";
  } else {
    msgEl.textContent = "No small repair made the reading a proper puzzle. Drag the 4 corners on Photo or edit clues below.";
  }

  // Editable clue grid (highlight cells dropped during repair or low confidence)
  for (let i = 0; i < 81; i++) {
    const ch = data.board[i];
    const rec = data.recognized[i];
    scanClueInputs[i].value = ch === "." ? "" : ch;
    const wasDropped = rec !== "." && ch === ".";
    const lowConf = ch !== "." && data.confidences[i] < 0.6;
    scanClueInputs[i].classList.toggle("bg-amber-400/20", wasDropped || lowConf);
    scanClueInputs[i].classList.toggle("text-amber-300", wasDropped || lowConf);
  }

  // Solution grid
  renderSolutionGrid(scanSolutionGridEl, data.board, data.solution, "size-8 text-sm");

  // Timings
  const t = data.timing;
  document.getElementById("scan-timings").textContent =
    `detect ${t.detect_ms.toFixed(1)} ms · warp ${t.warp_ms.toFixed(1)} ms · ` +
    `cells ${t.cells_ms.toFixed(1)} ms · recognize ${t.recognize_ms.toFixed(1)} ms · ` +
    `interpret ${t.interpret_ms.toFixed(1)} ms · total ${data.time_ms.toFixed(1)} ms`;
}

function setActiveStage(stage) {
  scanState.activeStage = stage;
  document.querySelectorAll(".stage-chip").forEach((chip) => {
    const active = chip.dataset.stage === stage;
    chip.className = active
      ? "stage-chip rounded-full bg-amber-400 px-3.5 py-1.5 font-semibold text-zinc-950"
      : "stage-chip rounded-full bg-zinc-800 px-3.5 py-1.5 text-zinc-300 hover:bg-zinc-700";
  });

  if (stage === "photo") {
    stageImageEl.src = scanState.photoUrl || "";
  } else if (scanState.response && scanState.response[stage]) {
    stageImageEl.src = `data:image/png;base64,${scanState.response[stage]}`;
  }
  document.getElementById("stage-caption").textContent = STAGE_CAPTIONS[stage] || "";
  renderCornerHandles();
}

document.querySelectorAll(".stage-chip").forEach((chip) => {
  chip.addEventListener("click", () => setActiveStage(chip.dataset.stage));
});

// ---- Draggable corner handles on Photo stage ---------------------------------
function renderCornerHandles() {
  const visible = scanState.activeStage === "photo" && scanState.showCorners && scanState.corners && scanState.response;
  cornerLayerEl.hidden = !visible;
  rerunCornersBtn.hidden = !visible;
  toggleCornersBtn.textContent = scanState.showCorners ? "Hide Corners" : "Adjust Corners";
  if (!visible) {
    cornerLayerEl.replaceChildren();
    return;
  }

  const [photoW, photoH] = scanState.response.photo;
  const labels = ["TL", "TR", "BR", "BL"];
  cornerLayerEl.replaceChildren();

  scanState.corners.forEach(([px, py], idx) => {
    const handle = document.createElement("button");
    handle.type = "button";
    handle.textContent = labels[idx];
    handle.className =
      "absolute -ml-3.5 -mt-3.5 flex size-7 cursor-grab items-center justify-center rounded-full border-2 border-zinc-950 bg-amber-400 text-[10px] font-bold text-zinc-950 shadow-lg active:cursor-grabbing";
    handle.style.left = `${(px / photoW) * 100}%`;
    handle.style.top = `${(py / photoH) * 100}%`;

    handle.addEventListener("pointerdown", (downEvent) => {
      downEvent.preventDefault();
      handle.setPointerCapture(downEvent.pointerId);
      const onMove = (moveEvent) => {
        const rect = cornerLayerEl.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) {
          return;
        }
        const nx = Math.max(0, Math.min(photoW - 1, ((moveEvent.clientX - rect.left) / rect.width) * photoW));
        const ny = Math.max(0, Math.min(photoH - 1, ((moveEvent.clientY - rect.top) / rect.height) * photoH));
        scanState.corners[idx] = [nx, ny];
        handle.style.left = `${(nx / photoW) * 100}%`;
        handle.style.top = `${(ny / photoH) * 100}%`;
      };
      const onUp = () => {
        handle.removeEventListener("pointermove", onMove);
        handle.removeEventListener("pointerup", onUp);
      };
      handle.addEventListener("pointermove", onMove);
      handle.addEventListener("pointerup", onUp);
    });

    cornerLayerEl.append(handle);
  });
}

toggleCornersBtn.addEventListener("click", () => {
  scanState.showCorners = !scanState.showCorners;
  if (scanState.showCorners && scanState.activeStage !== "photo") {
    setActiveStage("photo");
  } else {
    renderCornerHandles();
  }
});

rerunCornersBtn.addEventListener("click", () => {
  if (scanState.corners) {
    runScan(scanState.corners);
  }
});

// ---- File drop, browse, random sample, and clue re-solve ---------------------
function loadPhotoBlob(blob, expectedMeta = null) {
  if (scanState.photoUrl) {
    URL.revokeObjectURL(scanState.photoUrl);
  }
  scanState.fileBlob = blob;
  scanState.photoUrl = URL.createObjectURL(blob);
  scanState.expectedMeta = expectedMeta;
  runScan(null);
}

const dropZone = document.getElementById("drop-zone");
const photoInput = document.getElementById("photo-input");

photoInput.addEventListener("change", () => {
  if (photoInput.files && photoInput.files[0]) {
    loadPhotoBlob(photoInput.files[0], null);
  }
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("border-amber-400");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("border-amber-400");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("border-amber-400");
  const file = event.dataTransfer && event.dataTransfer.files[0];
  if (file) {
    loadPhotoBlob(file, null);
  }
});

document.getElementById("random-sample-button").addEventListener("click", async () => {
  const btn = document.getElementById("random-sample-button");
  const preset = document.getElementById("random-preset").value;
  btn.disabled = true;
  btn.textContent = "Generating...";
  showScanError("");
  try {
    const response = await fetch(`/api/random-sample?preset=${encodeURIComponent(preset)}`);
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "failed to generate sample");
    }
    const blob = base64ToBlob(data.photo, "image/png");
    loadPhotoBlob(blob, {
      preset: data.preset,
      seed: data.seed,
      puzzle: data.puzzle,
      expected_solution: data.expected_solution,
    });
  } catch (error) {
    showScanError(error.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate & Solve";
  }
});

document.getElementById("resolve-clues-button").addEventListener("click", async () => {
  const puzzle = scanClueInputs.map((input) => (input.value === "" ? "." : input.value)).join("");
  showScanError("");
  try {
    const response = await fetch("/api/solve-text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ puzzle }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "could not solve edited clues");
    }
    if (data.solved) {
      renderSolutionGrid(scanSolutionGridEl, puzzle, data.solution, "size-8 text-sm");
      document.getElementById("scan-message").textContent =
        `Edited clues solved in ${data.time_ms.toFixed(2)} ms (${data.unique ? "unique solution" : `${data.solution_count} solutions`}).`;
    } else {
      showScanError(data.error || "edited clues have no solution");
    }
  } catch (error) {
    showScanError(error.message);
  }
});

// Worked example. The transcription is from image90.dat, independent of OCR.
const studyPuzzle = [
  "53..7...8", ".....4925", "....2.17.",
  "..12..84.", ".4....2.9", "...4.7...",
  "98..617.2", ".75...381", "1....5..4",
].join("");
const studyCorners = [[86, 7], [514, 5], [528, 455], [81, 452]];
const studySteps = ["Input", "Binary", "Detection", "Corners", "Cells", "Check", "Solution"];
const studyEl = name => document.getElementById("study-" + name);
let studyIndex = 0;
let studyRun;

async function runStudy() {
  const photo = await fetch("/case-study.jpg");
  if (!photo.ok) throw new Error("Could not load photo 90.");
  const blob = await photo.blob();
  async function post(url, options) {
    const response = await fetch(url, { method: "POST", ...options });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The request failed.");
    return result;
  }
  function scan(corners) {
    const body = new FormData();
    body.append("image", blob, "image90.jpg");
    if (corners) body.append("corners", JSON.stringify(corners));
    return post("/api/solve", { body });
  }
  const [auto, aligned, solved] = await Promise.all([
    scan(), scan(studyCorners),
    post("/api/solve-text", {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ puzzle: studyPuzzle }),
    }),
  ]);
  if (!solved.unique || !solved.solution) throw new Error("The reference clues did not yield a unique solution.");
  return { auto, aligned, solved };
}

function describeStudyStep(index, { auto, aligned, solved }) {
  const coords = points => points.map(([x, y]) => `(${Math.round(x)}, ${Math.round(y)})`).join(" ");
  const outside = auto.corners.some(([x, y]) => x < 0 || y < 0 || x >= auto.photo[0] || y >= auto.photo[1]);
  const matches = board => [...studyPuzzle].filter((d, i) => d !== "." && board[i] === d).length;
  const falseReads = [...studyPuzzle].filter((d, i) => d === "." && aligned.recognized[i] !== ".").length;
  return [
    null,
    ["Separate ink from paper", auto.binary,
      "Rust converts the photo to grayscale. Each pixel is compared with the average brightness in a 15 × 15 neighborhood. A pixel counts as ink if it is more than 12% darker than that average.",
      "For example, a local average of 150 gives a cutoff of 132. A pixel at 110 counts as ink. Notice that the newspaper text survives this test too.",
      "src/vision/binarize.rs"],
    ["Inspect the automatic crop", auto.warped,
      "The detector looks for a connected grid and can search for straight lines when borders are broken. It maps four estimated corners to a square. This is the resulting crop.",
      `Detected corners in pixels, clockwise from top left: ${coords(auto.corners)}. ${outside ? "At least one corner lies outside the photo." : "Compare the crop with the original board."} The reader matched ${matches(auto.recognized)} of ${solved.givens} printed clues.`,
      "src/vision/grid.rs"],
    ["Correct the perspective", aligned.lines,
      "We marked the four corners by hand on the original photo. The second scan uses these saved points. A perspective transform maps the board to a 450 × 450 square, so each cell spans about 50 pixels. Amber marks show detected line positions.",
      `Manual corners in pixels: ${coords(studyCorners)}. Compare this square with the previous crop. In Scan, you can drag the corner handles yourself.`,
      "src/vision/warp.rs · src/vision/stages.rs"],
    ["Read the 81 cells", aligned.cells_view,
      "The reader trims each cell, removes ink touching the border and compares the remaining shape with digit templates. Green frames indicate confidence of at least 0.60. Amber frames indicate lower confidence.",
      `After alignment, ${matches(aligned.recognized)} of ${solved.givens} printed clues matched. The reader also marked ${falseReads} blank cells as digits. Confidence alone cannot verify a digit.`,
      "src/vision/cells.rs · src/vision/digits.rs"],
    ["Check the clues against the photo", null,
      "This grid shows the dataset’s published transcription. Amber marks every cell where the aligned scan disagreed. We use the transcription for the next step, just as you would correct the clues before solving.",
      `First row from the scan: ${aligned.recognized.slice(0, 9)}. Published row: ${studyPuzzle.slice(0, 9)}. A dot means empty. These ${solved.givens} clues are supplied separately from the image.`,
      "web/app.js · studyPuzzle → /api/solve-text"],
    ["Solve the verified puzzle", null,
      "The solver tracks which digits are available in each row, column and 3 × 3 box. It tries a cell with the fewest options first and backtracks if a choice leads to a conflict. It also checks for a second solution.",
      `Exactly one solution. White shows the ${solved.givens} verified clues and amber shows the ${81 - solved.givens} filled cells. For example, the first row becomes ${solved.solution.slice(0, 9)}.`,
      "src/sudoku/engine.rs"],
  ][index];
}

const studyButtons = studySteps.map((label, i) => {
  const button = document.createElement("button");
  button.textContent = `${i + 1}. ${label}`;
  button.onclick = () => showStudyStep(i);
  studyEl("steps").append(button);
  return button;
});

async function showStudyStep(index) {
  studyIndex = index;
  studyButtons.forEach((button, i) => {
    button.className = index === i ? ACTIVE_TAB : IDLE_TAB;
    button.setAttribute("aria-current", index === i ? "step" : "false");
  });
  studyEl("prev").disabled = index === 0;
  studyEl("next").textContent = index === 6 ? "Start over" : "Next · " + studySteps[index + 1];
  studyEl("count").textContent = `Step ${index + 1} of ${studySteps.length}`;
  const image = studyEl("image");
  const grid = studyEl("grid");
  grid.hidden = true;
  image.hidden = index !== 0;
  function caption(title, text, note, source) {
    studyEl("title").textContent = title;
    studyEl("text").textContent = text;
    studyEl("note").textContent = note;
    studyEl("source").textContent = source;
  }
  if (index === 0) {
    image.src = "/case-study.jpg";
    image.alt = "Newspaper Sudoku photographed with a Sony Ericsson S500i";
    caption("Start with a phone photo",
      "Baptiste Wicht’s dataset includes this 640 × 480 JPEG taken with a Sony Ericsson S500i. The printed grid sits next to newspaper text. The digits are slightly blurred.",
      "Follow the first row through the scan. It starts with 5 and 3. The app sends the original JPEG to /api/solve on this computer.",
      "src/api.rs · src/image_buf.rs");
    return;
  }
  caption("Processing the photo…", "Running the automatic and hand-aligned scans locally.", "The results are reused as you move between steps.", "");
  try {
    const result = await (studyRun ??= runStudy());
    if (studyIndex !== index) return;
    const [title, png, text, note, source] = describeStudyStep(index, result);
    caption(title, text, note, source);
    if (png) {
      image.src = "data:image/png;base64," + png;
      image.alt = title;
      image.hidden = false;
    } else {
      grid.hidden = false;
      renderSolutionGrid(grid, studyPuzzle, index === 5 ? studyPuzzle : result.solved.solution, "aspect-square text-lg");
      if (index === 5) {
        [...grid.children].forEach((cell, i) => {
          if (result.aligned.recognized[i] !== studyPuzzle[i]) cell.classList.add("bg-amber-400/30");
        });
      }
    }
  } catch (error) {
    studyRun = null;
    if (studyIndex === index) caption("Could not run the example", error.message, "Select this step again to retry.", "");
  }
}
studyEl("prev").onclick = () => showStudyStep(studyIndex - 1);
studyEl("next").onclick = () => showStudyStep((studyIndex + 1) % studySteps.length);
function openStudyLink() {
  if (location.hash === "#case-study") setMode("study");
}
window.addEventListener("hashchange", openStudyLink);
setMode(location.hash === "#case-study" ? "study" : "scan");
