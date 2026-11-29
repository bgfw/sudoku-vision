// Sudoku Vision: browser-side logic, written in plain JavaScript.
// Tailwind classes used here are picked up by the CLI's source scan.

// ---- Tabs --------------------------------------------------------------------
const tabs = {
  scan: document.getElementById("tab-scan"),
  type: document.getElementById("tab-type"),
  about: document.getElementById("tab-about"),
};
const panels = {
  scan: document.getElementById("panel-scan"),
  type: document.getElementById("panel-type"),
  about: document.getElementById("panel-about"),
};

const ACTIVE_TAB = "rounded-lg bg-amber-400 px-4 py-2 text-sm font-semibold text-zinc-950";
const IDLE_TAB = "rounded-lg px-4 py-2 text-sm font-medium text-zinc-400 hover:text-zinc-200";

function setMode(mode) {
  for (const [name, tab] of Object.entries(tabs)) {
    const active = name === mode;
    tab.setAttribute("aria-selected", String(active));
    tab.className = active ? ACTIVE_TAB : IDLE_TAB;
    panels[name].hidden = !active;
  }
}

tabs.scan.addEventListener("click", () => setMode("scan"));
tabs.type.addEventListener("click", () => setMode("type"));
tabs.about.addEventListener("click", () => setMode("about"));
// The Scan panel links back to Type.
document.querySelectorAll("[data-goto='type']").forEach((link) => {
  link.addEventListener("click", () => setMode("type"));
});

// ---- The 9x9 input grid --------------------------------------------------------
// One text input per cell; thick borders separate the 3x3 boxes.
const EXAMPLE_PUZZLE =
  "53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79";

const inputGrid = document.getElementById("input-grid");
const inputs = [];

for (let index = 0; index < 81; index++) {
  const input = document.createElement("input");
  input.type = "text";
  input.maxLength = 1;
  input.inputMode = "numeric";
  input.autocomplete = "off";
  input.setAttribute("aria-label", `row ${Math.floor(index / 9) + 1}, column ${(index % 9) + 1}`);
  input.className = cellClasses(index);
  input.addEventListener("input", () => {
    // Only digits 1-9 survive; anything else clears the cell.
    if (input.value !== "" && !/^[1-9]$/.test(input.value)) {
      input.value = "";
      return;
    }
    // Typing a digit moves the focus forward, like the sudoku apps do.
    if (input.value !== "" && index < 80) {
      inputs[index + 1].focus();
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
      inputs[moves[event.key]].focus();
    }
  });
  inputGrid.append(input);
  inputs.push(input);
}

function cellClasses(index) {
  const row = Math.floor(index / 9);
  const column = index % 9;
  // Box separators: thick right border after columns 2 and 5, thick bottom
  // border after rows 2 and 5.
  const thickRight = column === 2 || column === 5 ? "border-r-2 border-r-zinc-600" : "";
  const thickBottom = row === 2 || row === 5 ? "border-b-2 border-b-zinc-600" : "";
  return [
    "size-10 bg-transparent text-center text-lg font-medium text-zinc-100 outline-none",
    "border border-zinc-700/70",
    thickRight,
    thickBottom,
    "focus:bg-amber-400/10 focus:text-amber-200",
  ].join(" ");
}

// The result grid is read-only: clue digits in white, solved digits in amber.
const solutionGrid = document.getElementById("solution-grid");

function renderSolutionGrid(puzzleText, solutionText) {
  solutionGrid.replaceChildren();
  for (let index = 0; index < 81; index++) {
    const cell = document.createElement("div");
    const wasGiven = puzzleText[index] !== ".";
    const value = solutionText[index];
    cell.textContent = value === "." ? "" : value;
    const row = Math.floor(index / 9);
    const column = index % 9;
    const thickRight = column === 2 || column === 5 ? "border-r-2 border-r-zinc-600" : "";
    const thickBottom = row === 2 || row === 5 ? "border-b-2 border-b-zinc-600" : "";
    cell.className = [
      "flex size-10 items-center justify-center text-lg",
      "border border-zinc-700/70",
      thickRight,
      thickBottom,
      wasGiven ? "font-bold text-zinc-50" : "font-medium text-amber-300",
    ].join(" ");
    solutionGrid.append(cell);
  }
}

function badge(text, kind) {
  const badge = document.createElement("span");
  const styles = {
    good: "bg-emerald-400/10 text-emerald-300 ring-emerald-400/30",
    warn: "bg-amber-400/10 text-amber-300 ring-amber-400/30",
    bad: "bg-red-400/10 text-red-300 ring-red-400/30",
  };
  badge.className = `rounded-full px-3 py-1 text-xs font-medium ring-1 ${styles[kind]}`;
  badge.textContent = text;
  return badge;
}

// ---- Solving ---------------------------------------------------------------------
async function solve() {
  const values = inputs.map((input) => input.value);
  const puzzle = values.map((value) => (value === "" ? "." : value)).join("");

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
    renderResult(puzzle, data);
  } catch (error) {
    renderFailure(error.message);
  } finally {
    solveButton.disabled = false;
    solveButton.textContent = "Solve";
  }
}

function renderResult(puzzleText, data) {
  document.getElementById("result-empty").hidden = true;
  const content = document.getElementById("result-content");
  content.hidden = false;

  const badges = document.getElementById("result-badges");
  badges.replaceChildren();
  const errorLine = document.getElementById("result-error");
  errorLine.hidden = true;

  if (data.solved) {
    badges.append(
      badge(data.unique ? "unique solution" : `${data.solution_count} solutions`, data.unique ? "good" : "warn"),
      badge(`${data.givens} clues`, "good"),
    );
    renderSolutionGrid(puzzleText, data.solution);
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

function renderFailure(message) {
  document.getElementById("result-empty").hidden = true;
  const content = document.getElementById("result-content");
  content.hidden = false;
  const badges = document.getElementById("result-badges");
  badges.replaceChildren();
  badges.append(badge("bad request", "bad"));
  const errorLine = document.getElementById("result-error");
  errorLine.textContent = message;
  errorLine.hidden = false;
  solutionGrid.replaceChildren();
  document.getElementById("result-stats").textContent = "";
}

document.getElementById("solve-button").addEventListener("click", solve);

document.getElementById("example-button").addEventListener("click", () => {
  for (let index = 0; index < 81; index++) {
    inputs[index].value = EXAMPLE_PUZZLE[index] === "." ? "" : EXAMPLE_PUZZLE[index];
  }
});

document.getElementById("clear-button").addEventListener("click", () => {
  inputs.forEach((input) => (input.value = ""));
  inputs[0].focus();
});

setMode("type");
