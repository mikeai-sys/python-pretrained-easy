// Copyright (c) 2026 Mike Koci-Eliseart Company. All rights reserved.
//
// ppte postinstall bootstrap.
//
// Cross-platform setup for the Python CLI:
//   1. Find a Python 3.10+ interpreter (venv on Windows, else system python3).
//   2. Create an isolated venv inside the package.
//   3. Ask the data purpose:
//        - "collect data"  -> base deps only (search/crawl/fetch/render; lightweight)
//        - "AI training"   -> base + torch + transformers/trl/peft/datasets/accelerate
//      (PPTte_PROFILE env overrides the prompt for non-interactive/CI use.)
//   4. Detect hardware for torch: NVIDIA GPU (nvidia-smi) -> CUDA wheels;
//      Apple Silicon/Intel Mac -> MPS/CPU; else CPU.
//
// Skips silently if the venv already exists and ppte is importable (fast
// reinstall / node_modules cache).
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, rmSync, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import os from "node:os";

function readLine() {
  return new Promise((res) => {
    const rl = createInterface({ input: process.stdin, output: process.stdout });
    rl.question("", (a) => {
      rl.close();
      res(a);
    });
  });
}

const here = dirname(fileURLToPath(import.meta.url));
const pkgRoot = resolve(here, "..");
const pyRoot = join(pkgRoot, "python");
const venvDir = join(pkgRoot, ".venv");

const pythonBin = os.platform() === "win32" ? "python.exe" : "bin/python3";
const pipBin = os.platform() === "win32" ? "Scripts/pip.exe" : "bin/pip";
const venvPython = join(venvDir, pythonBin);
const venvPip = join(venvDir, pipBin);

function run(cmd, args, opts = {}) {
  const r = spawnSync(cmd, args, { stdio: "inherit", ...opts });
  if (r.status !== 0) {
    console.error(`[ppte] command failed: ${cmd} ${args.join(" ")}`);
    process.exit(r.status ?? 1);
  }
}

function which(cmd) {
  try {
    execFileSync(cmd, ["--version"], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
}

function findPython() {
  if (process.env.PPTE_PYTHON && existsSync(process.env.PPTE_PYTHON)) {
    return process.env.PPTE_PYTHON;
  }
  const candidates = os.platform() === "win32"
    ? ["python", "py -3.12", "py -3.11", "py -3.10"]
    : ["python3.12", "python3.11", "python3.10", "python3"];
  for (const c of candidates) {
    if (which(c)) return c;
  }
  return null;
}

function hasNvidiaGpu() {
  if (os.platform() === "win32") {
    return which("nvidia-smi") || spawnSync("nvidia-smi", { stdio: "ignore" }).status === 0;
  }
  return which("nvidia-smi");
}

// Returns the PyTorch wheel index URL for CUDA (x64 Linux/Windows w/ NVIDIA GPU),
// or null for CPU / macOS (PyPI torch already ships MPS support).
function torchIndex(platform, arch, gpu) {
  if (gpu && arch === "x64" && (platform === "linux" || platform === "win32")) {
    return "https://download.pytorch.org/whl/cu121";
  }
  return null;
}

const baseReqs = [
  "pyyaml>=6.0",
  "requests>=2.31",
  "beautifulsoup4>=4.12",
  "lxml>=5.0",
  "duckduckgo_search>=5.0",
];
const mlReqs = [
  "transformers>=4.40",
  "trl>=0.8",
  "peft>=0.10",
  "datasets>=2.19",
  "accelerate>=0.29",
];

console.log("[ppte] bootstrapping (first install only) ...");
let python = findPython();
if (!python) {
  console.log("[ppte] no python found; attempting to install ...");
  spawnSync(process.execPath, [join(here, "install-python.mjs")], { stdio: "inherit" });
  python = findPython();
}
if (!python) {
  console.error(
    "[ppte] No Python 3.10+ found. Install Python from https://www.python.org/downloads/ then re-run npm install."
  );
  process.exit(1);
}
console.log(`[ppte] using python: ${python}`);

// Create the venv. Uses `--without-pip` + get-pip bootstrap as a fallback so
// systems without the python3.x-venv package (missing ensurepip) still work.
// A failed `python -m venv` can leave a partial .venv behind, so this always
// wipes and rebuilds to guarantee a consistent state.
function createVenv(python) {
  let r = spawnSync(python, ["-m", "venv", venvDir], { stdio: "inherit" });
  if (r.status === 0) return true;

  console.log("[ppte] standard venv failed; retrying with --without-pip ...");
  rmSync(venvDir, { recursive: true, force: true });
  r = spawnSync(python, ["-m", "venv", "--without-pip", venvDir], { stdio: "inherit" });
  if (r.status !== 0) return false;

  // Bootstrap pip into the pip-less venv via get-pip.py.
  const getPip = join(venvDir, "get-pip.py");
  const dl = spawnSync(
    process.platform === "win32" ? "powershell" : "curl",
    process.platform === "win32"
      ? ["-Command", "Invoke-WebRequest -Uri https://bootstrap.pypa.io/get-pip.py -OutFile", getPip]
      : ["-fsSL", "https://bootstrap.pypa.io/get-pip.py", "-o", getPip],
    { stdio: "inherit" }
  );
  if (dl.status !== 0) return false;
  const boot = spawnSync(venvPython, [getPip, "--quiet"], { stdio: "inherit" });
  return boot.status === 0;
}

function venvUsable() {
  return existsSync(venvPython) && existsSync(venvPip);
}

if (!venvUsable()) {
  if (!createVenv(python)) {
    console.error(
      `[ppte] Could not create a virtualenv. Install ${python === "python3" ? "python3-venv" : `${python}-venv`} (Debian/Ubuntu) or ` +
        "`python3-virtualenv` (macOS) then re-run npm install."
    );
    process.exit(1);
  }
  console.log("[ppte] created venv");
}

// Hardware detection (for torch wheels).
const platform = os.platform();
const arch = os.arch();
const gpu = hasNvidiaGpu();
const cudaIndex = torchIndex(platform, arch, gpu);
console.log(`[ppte] platform=${platform} arch=${arch} nvidia_gpu=${gpu ? "yes" : "no"}`);
if (cudaIndex) console.log(`[ppte] torch index: ${cudaIndex}`);

// --- Data purpose: collect (lightweight) vs AI training (full ML stack) ------
function normalizeProfile(s) {
  const v = String(s || "").trim().toLowerCase();
  if (["train", "ai", "training", "ml", "yes", "y"].includes(v)) return "train";
  if (["collect", "data", "collect-data", "collectdata"].includes(v)) return "collect";
  return null;
}

const PROFILE_PROMPT =
  "\n[ppte] What's your data purpose?\n" +
  "       1) Just collect data  - lightweight (search/crawl/fetch/render); no ML stack\n" +
  "       2) AI training        - also installs torch + transformers/trl/peft (run/train/img; ~3-4 GB)\n" +
  "       Enter 1 or 2 [default 1]: ";

async function resolveProfile() {
  // Env override first (works in non-interactive / CI).
  const fromEnv = normalizeProfile(process.env.PPTE_PROFILE);
  if (fromEnv) return fromEnv;
  // Prompt only on a real terminal; otherwise stay lightweight by default so a
  // silent npm postinstall never triggers a multi-GB download.
  const tty = process.stdin.isTTY && process.env.npm_config_loglevel !== "silent";
  if (!tty) return "collect";
  process.stdout.write(PROFILE_PROMPT);
  const line = (await readLine()) ?? "";
  const v = line.trim();
  return v === "2" || normalizeProfile(v) === "train" ? "train" : "collect";
}

const profile = await resolveProfile();
const wantMl = profile === "train";
// Record the mode so re-bootstraps/reinstalls know it (no re-prompt).
try {
  writeFileSync(join(venvDir, "ppte-profile"), profile + "\n");
} catch {
  /* best effort */
}
console.log(
  wantMl
    ? "[ppte] purpose: AI training (torch + ML toolchain will be installed)"
    : "[ppte] purpose: collect data (lightweight). Add the ML stack later: `ppte install txt`"
);

console.log("[ppte] installing base dependencies ...");
run(venvPip, ["install", "--upgrade", "pip", "--quiet"]);
run(venvPip, ["install", "--quiet", ...baseReqs]);

let installedMl = false;
if (wantMl) {
  // torch FIRST, from the CUDA index when applicable (--index-url applies only
  // to torch; the torch index does not host transformers/trl). Then the rest
  // from PyPI so torch isn't re-resolved to a CPU build.
  console.log("[ppte] installing torch ...");
  const torchArgs = ["install", "--quiet", "torch"];
  if (cudaIndex) torchArgs.push("--index-url", cudaIndex);
  run(venvPip, torchArgs);

  console.log("[ppte] installing ML toolchain (transformers, trl, peft, datasets, accelerate) ...");
  run(venvPip, ["install", "--quiet", ...mlReqs]);
  installedMl = true;
}

// Make the outcome explicit so no tool later fails with a confusing error.
if (installedMl) {
  console.log(
    "\n[ppte] INSTALL COMPLETE. The ML toolchain (torch) is installed - all tools work (run/train/rag/img included).\n"
  );
} else {
  console.log(
    "\n[ppte] INSTALL COMPLETE (DATA COLLECTION mode). search/crawl/fetch/render/links work.\n" +
      "       To enable AI training tools (run/train/rag --summarize/img), install the ML stack:\n" +
      "         ppte install torch     (torch only)\n" +
      "         ppte install txt       (torch + transformers/trl/peft/datasets)\n" +
      "         ppte install img       (+ diffusers/torchvision for images)\n"
  );
}

// Install the bundled project itself (registers the `ppte` console script).
run(venvPip, ["install", "--quiet", "--no-deps", "-e", pyRoot]);
console.log("[ppte] done. Run `npx ppte --help` to verify.");