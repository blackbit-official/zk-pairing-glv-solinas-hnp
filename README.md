# Endomorphism, 2-Adic, and Solinas Lattice Cryptanalysis of the Hidden Number Problem on Pairing, Cycle, and Passkey Curves

- **Author:** Ahmad Shadid (BlackBit — `5@blackbit.sh`)
- **Primary arXiv Category:** `cs.CR` (Cryptography and Security); cross-list `math.NT` (Number Theory)
- **2020 MSC:** `94A60, 11G05, 11R18, 11Y16`

---

## Repository Contents

| Path | Description |
| :--- | :--- |
| `main.tex` | Self-contained `amsart` LaTeX manuscript (pure 7-bit ASCII, `pdflatex` and `tectonic` compatible) |
| `references.bib` / `main.bbl` | Verified standalone BibTeX bibliography and pre-built `.bbl` for arXiv AutoTeX |
| `main.pdf` | Compiled publication PDF |
| `arxiv_submission.tar.gz` | Sanitized standalone arXiv source archive (`main.tex`, `main.bbl`, `figures/*.pdf`; UID/GID `0`, zero local metadata) |
| `ARXIV_METADATA.txt` | Ready-to-paste arXiv web submission fields (Title, Author, Categories, MSC, `<1920`-char MathJax Abstract) |
| `generate_figures.py` | Reproducible matplotlib script generating all 7 vector PDF (`Type 42` TrueType + CM math) and PNG figures from `receipts/` |
| `package_arxiv.py` | Builds `arxiv_submission.tar.gz` + `ARXIV_METADATA.txt` and verifies isolated zero-`.bib` compilation in a temporary directory |
| `verify_paper.py` | Automated symbolic-math, JSON-receipt, bibliography, LaTeX-log, and arXiv-hygiene verification suite |
| `build.sh` | End-to-end build, figure generation, arXiv packaging, and verification script |
| `receipts/` | Structured JSON benchmark records from local synthetic CPU and NVIDIA B200 GPU experiments |
| `benchmarks/` | Complete synthetic CPU/GPU benchmark suite, core curve/lattice modules (`config.py`, `curves.py`, `lattice.py`, `nonce.py`), C/GMP-LLL (`gmp_lll_bridge.c`), and CUDA kernels (`cuda_glv_engine.cu`, `wagner_hbm3e.cu`) |

---

## Building and Verifying Locally

```sh
./build.sh
```

`./build.sh` regenerates all 7 figures, compiles `main.pdf` and `main.bbl`, builds and isolated-tests `arxiv_submission.tar.gz`, and executes the full automated assertion suite.

## Uploading to arXiv

1. Upload **`arxiv_submission.tar.gz`** in the arXiv **Add Files** step.
2. Copy the **Title**, **Authors**, **Category (`cs.CR`)**, **MSC-class**, and **Abstract** directly from **`ARXIV_METADATA.txt`**.
