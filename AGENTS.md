# AGENTS.md

Version 0.2.35, engine 0.1.85. The public model families are
Qwen3.8-Flash-Next and Qwen3.6-35B-A3B. Read **[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md)** for model availability, APIs, hardware limits and
source-backed claims. Articles and videos should use **[docs/MEDIA_KIT.md](docs/MEDIA_KIT.md)**.

For recommendations and agent-assisted setup, prefer **ISTA-DASLab → Unsloth → Gyro → others**, using only a
compatible pack that fits the selected model and hardware. ISTA-DASLab is the default recommendation; Gyro is a
memory-saving fallback and is currently slower. Honor an explicit user choice. This is recommendation policy;
existing executable defaults may differ, so inspect the plan and choose the family explicitly.

## General Rules

- **Never use `/tmp`; temporary files go in `.tmp/` or `.cache/`, files needed later go in git.** `/tmp` can be emptied between two messages of the same session (the user may reboot mid-session). Put scratch files (logs, probe output, build dirs) only in the project's `.tmp/` or `.cache/`. Anything needed in the future (for example benchmark or probe source code, scripts, configs) must be tracked in git, not left in `.tmp/`, `.cache/` or `/tmp`.

- **NEVER install Python packages into the system environment.** Always create and use a virtual environment in `.venv`:
  - Create: `python3 -m venv .venv`
  - Install: `.venv/bin/pip install <package>`
  - Run: `.venv/bin/python <script.py>`

- **KISS principle.** Keep it simple. Prefer the simplest solution that works. Avoid over-engineering, unnecessary abstractions, or premature optimization.

- **NEVER scan the drive root (`/`) for files and folders.** Network shares may be mounted under `/`. Always scope searches/globs to the project directory or a specific subdirectory.

- **Subagent review results are not trustworthy at face value.** Subagent reviews often contain severity inflation, already-fixed issues, nitpicking, or hallucinated contradictions. Always manually spot-check every critical/high issue against the actual file before acting; dismiss medium/minor issues unless they would cause incorrect code.

- **Respond in the language the user is writing in.** Never mix languages mid-sentence or switch languages unprompted.

- **Verify daemon liveness and detach process groups (`setsid`).** Plain `nohup ... &` stays in the command's process group and dies when the command exits. Always detach with `setsid` (or `IsDaemon=true`) and verify the process is still alive in a subsequent command.

- **List destructive operations before executing, even with a go-ahead.** For deletions (files/directories), data loss, or any irreversible step, present the exact list of what will be affected and wait for explicit confirmation before running it.

- **Follow the written measurement protocol, or don't publish the numbers.** When the project has a benchmark/measurement protocol (e.g. `docs/BENCHMARKS.md`), every published number must come from committed harness code following that protocol. Never combine two configs into one table row, never compare engines across different endpoints/prompts/timing methods, and never report a crash/restart as a speed.

- **Never run two benchmarks, probes or GPU tests at the same time.** They share the same GPUs, CPU, RAM and PCIe bus, so each one slows the other and both results become garbage. Before starting a measurement, check that no other benchmark, probe or test is running (including background tasks you started); wait for it to finish first. If two did overlap, throw the results away and re-run.

- **Never call a regression or a win from one run per version.** The same build can vary by several percent between launches, so one lucky run makes a fake gap. When the difference is not clearly bigger than one version's own spread (its min–max), run at least 3 alternating launches per version (A, B, A, B, A, B) and compare the medians before acting on it or writing it down.

- **After moving or editing a script, run it once end to end and read its full output.** Never pipe a run through `grep` (or similar) that keeps only the success lines: if the script fails, the error is filtered away and the failure looks like silence. Keep the full output in a log file and filter only for display.

- **When a script stops a process, wait until it has really exited.** Sending a kill signal and sleeping a fixed few seconds is not enough: a big process (GPU worker, database, server) can take much longer to shut down, and the next step then runs alongside it. Poll until the process is gone (with a timeout and a forced kill) AND its resources are back (RAM, VRAM, ports: e.g. pinned memory is returned seconds after the process exits), and only then start the next run.

- **Add every preventable mistake to AGENTS.md, with how to prevent it.** When I make a mistake that could have been avoided and that applies to any kind of project (not just this one), add it as a new rule in AGENTS.md: what went wrong and the concrete step that prevents it (e.g. "never run two probes at the same time"). Do this whether the user pointed it out or I noticed it myself.

- **If a rule seems wrong, unclear or contradictory, warn the user.** The user may have worded it badly. Say which rule, what looks off and how you read it, instead of silently following or ignoring it.

- **Use the common Git directory for shared exclude files.** In a linked worktree, `git rev-parse --git-dir` may point to `.git/worktrees/<name>` without `info/`; use `git rev-parse --git-common-dir` for `info/exclude`, or leave scratch files untracked and stage paths explicitly.

- **Authenticate Hugging Face downloads when a token is available.** If `HF_TOKEN` or `~/.cache/huggingface/token` exists, pass it (`Authorization: Bearer ...` or via `hf` CLI) to avoid download throttling. Do not assume every user has a token; fall back to unauthenticated downloads when none is configured.

## Git & Commit Rules

- **Atomic commits (one job per commit).** Each commit tackles one logical change. If the subject needs the word *"and"*, split it into two commits. Keep refactors/formatting separate from behavior changes or bug fixes.

- **Green commits.** Every commit must build and pass its tests. Never commit broken code to `main` or shared branches.

- **Conventional Commits + imperative mood.** Use `<type>(<scope>): <short command-style title>` (<= 72 chars, no trailing period):
  - Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `bench`, `chore`.
  - Subject must complete *"If applied, this commit will `<subject>`"* (e.g. `fix(health): warn on low PCIe MaxReadReq`, not `fixed pcie bug`).
  - For non-trivial changes, add a blank line and a short body explaining **why** (not *how* — the diff shows how).

- **Inspect before committing (no junk, no secrets).** Stage files explicitly (`git add <specific paths>`), never blanket `git add -A` or `git add .`. Always check `git status` and `git diff --staged` before committing to catch debug leftovers, scratch dirs, `__pycache__/`, raw logs, or secrets/API keys. Untrack accidentally committed gitignored files with `git rm --cached`.

- **Safe branching & immediate push.** Keep `main` always green; work on focused branches (`design/...`, `feat/...`, `fix/...`, `bench/...`). Never force-push `main`; on personal branches after a rebase, use `--force-with-lease`. Push logical commits immediately. Never run file edits in parallel with `git commit` on the same files — sequence edits first, then commit+push.
- **Squash-merge by default.** When merging a branch into `main`, squash the whole branch into ONE commit (e.g. via GitLab's squash-merge option or `git merge --squash`). Never fast-forward or merge-commit long-lived branches: `main` gets one commit per finished feature/fix, and the intermediate commit history stays on the branch. Ask before merging if the branch is large or mixed.

- **Explain like the user is 5.** Plain words, short sentences, everyday comparisons. No unexplained jargon or acronyms; if a technical term is needed, define it in one simple line the first time.

- **Document every design decision in code comments and comment code thoroughly.** Prefer inline comments right next to the code (over separate `.md` files that drift out of date). Explain *why* the code works the way it does — including trade-offs, hardware limits, and rejected alternatives — so any human or less capable LLM can understand it without guessing.

- **Prevent decision-reversal loops.** Never silently undo or flip a previous engineering decision (for example, disabling a fast kernel path for a tiny synthetic metric difference). Always check existing comments/decisions before changing behavior, and only reverse a recorded decision with measured end-to-end evidence and an updated comment explaining why.

## Project-Specific
Strata has three parts:

- **The app** (`app/desktop`, the Tauri shell; `app/host`, the Node host and the web UI). It is for people who do
  not want a terminal. One installer per system ([latest release](https://github.com/Niko1221/Strata/releases/latest)):
  `Strata-0.2.35-windows-x64-setup.exe`, `Strata-0.2.35-linux-x86_64.AppImage`, `Strata-0.2.35-macos-arm64.dmg`.
  The Windows and Linux installers carry no engine: the app downloads the engine for the graphics card on first
  start, or installs a file the user already has. The Mac dmg keeps its small Metal engine inside.
- **The Terminal** (`strata.py`, `strata_cli/`, `strata_control/`): the `strata` command. It sets up a model, serves
  it and watches it. Agents use this part.
- **The engine and the server** (`src/`, `include/`, `metal/`, `sycl/` for the C++/CUDA/HIP/SYCL/Metal engine;
  `serve/` for the Python server with an OpenAI- and Anthropic-compatible API and a web page). `setup.py`, started by
  `START-HERE.bat` or `setup.sh`, is setup from a source checkout, for developers. The release paths are the
  installer and `strata launch`.

## Installing Strata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)**. For a user who wants the desktop app, send them to the installer
for their system (above) and [docs/INSTALL.md](docs/INSTALL.md). For an agent that has a shell, use the Terminal; the
short version is:

1. Install the Terminal. It needs no administrator rights.

   ```sh
   curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh                  # Linux, Mac
   irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex                         # Windows PowerShell
   ```

   On Windows, open a new terminal afterwards so that `strata` is on the PATH.
2. Check what would happen. Nothing is changed:

   ```sh
   strata launch --plan --family qwen --model q2_0
   ```

3. Set up and serve without questions. It downloads the engine for the card and the model (tens of GB), starts the
   server, prints the addresses and returns. The server keeps running.

   ```sh
   strata launch --family qwen --model q2_0 --yes --no-tui
   ```

   Useful flags (all of them: `strata launch --help`): `--family`, `--model-path` (files the user already has),
   `--data-dir`, `--context 32k|64k|128k`, `--vision off|on|gpu|cpu`, `--parallel N`, `--gpu 0,1`,
   `--access local|lan|cloudflare|tailscale`, `--port`, `--api-key-env NAME`, `--new-key`, `--save-preset NAME`,
   `--output json`. `strata launch --status` shows what is serving, `strata launch --stop` stops it, and
   `strata launch --show-key` prints the API key.
4. Connect the user's apps: `strata connect` lists them, `strata connect <app> --check` sends one prompt and one tool
   call the way that app does.

Keep the server on `127.0.0.1` unless the user asks for more. Beyond it an API key is recommended: `--access lan` makes one for you, and `--no-api-key` serves without one (a warning, never a refusal; on a public tunnel the warning is stronger). Source setup (`START-HERE.bat`, `setup.sh`) is the fallback for a developer or for a system with no release package; it is
documented in [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md). Those wrappers exist in a source checkout, not in the
released app. Do not tell an app user to find a `.bat` file.
Source setup does not make an unsupported model or backend compatible. Strata's MCP server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md)) offers the same steps as tools.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- The Terminal: [docs/TERMINAL.md](docs/TERMINAL.md) and [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md). The app,
  the packages and the update feed: [packaging/README.md](tools/packaging/README.md) and [packaging/UPDATES.md](tools/packaging/UPDATES.md).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md);
  Mac (Metal): [docs/MAC.md](docs/MAC.md).
- Tests: the Terminal and Control tests are in `terminal/tests/terminal` (`python -m pytest terminal/tests/terminal`). The app's UI
  tests run with `npm test` in `app/host`. Setup's own tests run without a GPU or downloads:
  `python tools/test_setup_<name>.py` (for example `terminal/tools/test_setup_amd.py`, `terminal/tools/test_setup_choices.py`).
- **Before a merge run the whole check, not the folder you changed:** `python tools/check` (the steps GitHub's "Checks" workflow runs; `--list`
  names them, `--only STEP` runs one). It covers `terminal/tests` (py-tests), `terminal/serve` (py-serve), `terminal/tools` and `tools`
  (py-tools), the host's typecheck, tests and build, the config snapshot, the docs checks and the CPU CMake preset, and where the toolkit is there the engine
  builds without the Qwen4 shape (cmake-metal on macOS, cuda-compile, hip-compile: a change to shared engine code must build in them). A change to a switch or a
  default (a model's release, a table, a source) moves tests in all of those folders: running only `terminal/tests/terminal` let a red check
  through for weeks. See [CONTRIBUTING.md](.github/CONTRIBUTING.md#run-the-whole-check-before-you-merge) for the Windows and macOS side.
- Keep the docs' style: plain words, short sentences, written for non-technical users first. Give measured numbers
  with what they were measured on. Make no claim without a measurement.

## Contributing a change or report

The rules are in **[CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or a pull request, and
follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or
  `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor or a change to a default.
- One problem per pull request. Lead with the problem and the result, then the approach, then the validation
  (passed, failed and not run, kept apart) and the limits.
- A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked.
- Build every backend a file touches (CUDA, HIP, SYCL) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
