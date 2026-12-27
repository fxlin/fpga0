# AGENTS.md — fpga-llm-101

See [CLAUDE.md](CLAUDE.md) for environment setup, commands, the numerics contract, verification
status, and known gotchas.

## What belongs in `docs/`

Put all cross-lab documentation, operational guides, and investigation reports in `docs/` — never
at the repository root:

- **Curriculum & standalone tutorials** (`NN-*.md` such as `00-fpga-concepts.md`–`04-next-steps.md`,
  plus topic tutorials such as `u55c-dsp-tutorial.md`): cross-lab conceptual background and
  reference math.
- **Playbooks** (`PLAYBOOK-*.md`, plus supporting config artifacts such as `docs/aws/`): toolchain
  setup, AWS provisioning/teardown, and hardware buying guides.
- **Findings & run reports** (`FINDING-*.md` and dated `FINDINGS-YYYY-MM-DD-*.md`): hardware
  shakedowns, benchmark/run logs, architecture comparisons, and design-space analyses.
- **Course-level drafts & proposals** (e.g., `fpga_ai_challenge_draft.md`): working docs that span
  the course rather than a single lab.

Keep outside `docs/`:
- **Repo root:** entry-point and meta files only (`README.md`, `AGENTS.md`, `CLAUDE.md`,
  `pytest.ini`, `requirements.txt`, `conftest.py`).
- **Per-lab tutorials & run instructions:** `labs/labN_*/README.md`.
- **Optional target docs:** `extras/*/README.md`.

## Documentation & writing style

Applies to `docs/`, `README.md`, and `labs/*/README.md`:

- **Audience:** Practicing AI-infra / systems engineers new to FPGAs — not college students. Write
  like a crisp engineering tutorial, never a chatty textbook.
- **No unexplained forward references:** Order sections bottom-up so every hardware term and
  acronym (e.g., `RTL`, `LUT6`, `FF`, `BRAM`, `URAM`, `SDP`, `AXI4`, `SLR`) is defined on or
  before its first use.
- **Direct, tight sentences:** Lead with the fact, not throat-clearing.
  - Bad: *"Now that you know what logic, registers, and streams do, here are the physical building
    blocks etched onto a modern AMD FPGA. They fall into two categories:"*
  - Good: *"Physical building blocks on an AMD FPGA fall into two categories:"*
- **Cut filler:** No rhetorical questions (*"What if your path is too slow?"*), meta-narration
  (*"Before looking at…"*, *"Let's count…"*, *"Ready to scale…?"*), or redundant outros.
- **High signal density:** Prefer compact comparison tables, concrete numbers, ASCII timing
  diagrams, and 2-line bug-vs.-fix code snippets over long prose paragraphs.
- **Verify math and links:** Recompute bit widths, bandwidth, throughput, and cost arithmetic
  before writing. Keep all relative links and GitHub heading anchors valid across `docs/`,
  `README.md`, and `labs/`.
