# Layered Hit Timing and Pointing-Free 4D Seeding for Large-Radius Tracking at ⟨μ⟩ = 200

Code, frozen analysis protocols, numerical result tables, unit tests, upstream software patches, and LaTeX manuscript sources accompanying the study:

> **Layered hit timing and pointing-free four-dimensional seeding for large-radius tracking at ⟨μ⟩ = 200**
> *(Preprint / JINST submission in preparation)*

## Repository Scope

To keep the repository lightweight and reproducible, **large raw simulation datasets and per-event production `.npz` files are not stored in Git**. All code, frozen analysis protocols, cryptographic checksums, summary metrics, plotting scripts, and paper sources are included here:

- `src/offset4d/` — Core Python / Numba package implementing data hygiene (deterministic row shuffling, analytic helix truth), out-of-time pile-up folding, stereo endcap space-point construction, pointing-free chord-distance 4D triplet seeding, cellular-automaton chaining, greedy ambiguity resolution, and weighted circle + linear-z track fitting.
- `configs/` — Frozen pre-registration protocols (`prereg_v3_1.json`, `prereg_phase2_v1.json`) and their SHA-256 checksums.
- `scripts/` — End-to-end analysis, exploratory verification, plotting, and manuscript self-check scripts (`phase0/`, `phase1/`, `phase2/`, `phase2_exploratory/`, `phase3/`).
- `tests/` — Automated `pytest` suite verifying data hygiene, timing models, triplet equivalence, space-point construction, and track reconstruction.
- `outputs/` — Lightweight summary JSON/Markdown tables, frozen provenance manifests (`phase2_provenance_SHA256SUMS.txt`), and upstream software patches (DD4hep primary-vertex backport diff and ACTS seeding time-cut C++ unit tests).
- `paper/` — LaTeX manuscript (`main.tex`, `references.bib`) and vector figures (`figures/*.pdf`).

*Note on package naming:* The Python package directory `src/offset4d/` retains its original name because 16 source files are cryptographically bound by SHA-256 checksums in `configs/prereg_phase2_v1.json` and the provenance appendix of the paper. Line endings are preserved verbatim via `.gitattributes` (`* -text`) so raw downloads and clones match the published SHA-256 checksums byte-for-byte.

## Verifying Frozen Checksums

All frozen protocols, source files, and primary summary metrics are preserved byte-for-byte. You can verify the hashes listed in the paper directly:

```bash
sha256sum \
  configs/prereg_v3_1.json \
  configs/prereg_phase2_v1.json \
  outputs/phase1/phase1_metrics.json \
  outputs/phase2/phase2_metrics.json \
  outputs/phase2/phase2_provenance_SHA256SUMS.txt
```

## External Data & Reproduction

1. **Public simulation dataset:** `CERN/ColliderML-Release-1` (Open Data Detector, Geant4 + DD4hep, $\sqrt{s} = 14\text{ TeV}$, $B = 3\text{ T}$), available on Hugging Face (`CERN/ColliderML-Release-1`).
2. **Displaced signal sample fix:** As documented in the paper, the released `higgs_portal_pu0` sample is affected by a DD4hep primary-vertex bug fixed upstream in `AIDASoft/DD4hep#1717` (DD4hep `v01-39`). The neutralised backport diff used to regenerate the displaced $H \to ss \to 4b$ signal samples on the ColliderML software stack is provided under `outputs/patches/`.
3. **Environment & tests:**
   ```bash
   python -m venv .venv
   # activate .venv, then install: numpy scipy numba pyarrow matplotlib pytest psutil
   PYTHONPATH=src pytest tests/
   ```
4. **Manuscript compilation & automated verification:**
   ```bash
   cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
   python -I scripts/phase3/check_paper.py
   ```

## License

- Code and scripts: [MIT License](LICENSE).
- Manuscript text and figures: © The Authors (all rights reserved until publication / CC-BY-4.0 upon arXiv/JINST release).
