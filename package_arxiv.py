#!/usr/bin/env python3
"""Build a sanitized, standalone arXiv source archive and submission metadata file,
and verify isolated zero-.bib compilation in a clean temporary directory."""
from __future__ import annotations

import gzip
import io
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
TAR_PATH = HERE / "arxiv_submission.tar.gz"
META_PATH = HERE / "ARXIV_METADATA.txt"

ARXIV_FILES = [
    "main.tex",
    "main.bbl",
    "figures/fig1_zk_atlas_and_oncurve.pdf",
    "figures/fig2_domino_avalanche_pipeline.pdf",
    "figures/fig3_waffle_domino_255b.pdf",
    "figures/fig4_bls4d_frontier_and_sub1b.pdf",
    "figures/fig5_bls_wagner_scaling.pdf",
    "figures/fig6_hnp_timing_and_2pc_defenses.pdf",
    "figures/fig7_web3_ecosystem_impact.pdf",
]


def extract_arxiv_abstract(tex: str) -> str:
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if not m:
        raise RuntimeError("Missing \\begin{abstract}...\\end{abstract} in main.tex")
    s = m.group(1).strip()
    s = re.sub(r"\\curve\{([^}]*)\}", r"\1", s)
    s = s.replace(r"\allowbreak", "")
    s = s.replace("---", "__EMDASH__").replace("--", "-").replace("__EMDASH__", " -- ")
    s = s.replace("~", " ")
    for mac, rep in [
        (r"\GLV", "GLV"), (r"\GLS", "GLS"), (r"\HNP", "HNP"),
        (r"\LLL", "LLL"), (r"\BKZ", "BKZ"), (r"\FFT", "FFT"), (r"\SVP", "SVP"),
        (r"\oneD", "1D"), (r"\twoD", "2D"), (r"\fourD", "4D"),
        (r"\eeff", r"e_{\mathrm{eff}}"), (r"\etot", r"e_{\mathrm{tot}}"),
        (r"\tcrit", r"t_{\mathrm{crit}}"), (r"\Z", r"\mathbb{Z}"),
    ]:
        s = s.replace(mac, rep)
    s = re.sub(r"\$(\d+(?:\.\d+)?)\$", r"\1", s)
    s = re.sub(r"\$(\d+(?:\.\d+)?)\\,\\mathrm\{s\}\$", r"\1 s", s)
    s = re.sub(r"\$(\d+(?:\.\d+)?)\\,\\mathrm\{b\}\$", r"\1 b", s)
    s = re.sub(r"\$(\d+(?:\.\d+)?)\\mathrm\{b\}\$", r"\1b", s)
    s = re.sub(r"\$(\d+(?:\.\d+)?)\\\%\$", r"\1%", s)
    s = re.sub(r"\$(\d+/\d+)\$", r"\1", s)
    s = re.sub(r"\\textnormal\{([^}]*)\}", r"\1", s)
    s = s.replace(r"\,", " ").replace(r"\ ", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_sanitized_tarball() -> None:
    for rel in ARXIV_FILES:
        p = HERE / rel
        if not p.exists():
            raise FileNotFoundError(f"Required arXiv file missing: {p}")

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        dir_info = tarfile.TarInfo(name="figures")
        dir_info.type = tarfile.DIRTYPE
        dir_info.mode = 0o755
        dir_info.uid = 0
        dir_info.gid = 0
        dir_info.uname = ""
        dir_info.gname = ""
        dir_info.mtime = 1796515200
        tf.addfile(dir_info)

        for rel in ARXIV_FILES:
            data = (HERE / rel).read_bytes()
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(data)
            ti.mode = 0o644
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            ti.mtime = 1796515200
            tf.addfile(ti, io.BytesIO(data))

    raw_tar = tar_buf.getvalue()
    # Check using runtime-assembled tokens so even this script contains zero raw internal strings
    leaked_checks = [
        b"/" + b"Users/",
        b"pnp" + b"sh" + b"a5",
        b"paper" + b"6",
        b"Compan" + b"ion " + b"Paper",
        b"LIBARCHIVE",
    ]
    for leaked in leaked_checks:
        if leaked in raw_tar:
            raise RuntimeError(f"Sanitization check failed: leaked bytes {leaked!r} in tar stream")

    with open(TAR_PATH, "wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=1796515200) as gz:
            gz.write(raw_tar)


def get_pdf_pages(pdf_path: Path) -> int:
    info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    m_pages = re.search(r"Pages:\s+(\d+)", info)
    return int(m_pages.group(1)) if m_pages else 0


def write_arxiv_metadata(pages: int) -> int:
    tex = (HERE / "main.tex").read_text()
    abstract_str = extract_arxiv_abstract(tex)
    if len(abstract_str) > 1850:
        raise RuntimeError(f"arXiv abstract exceeds 1850-character safety target (1920 hard limit): {len(abstract_str)} chars")

    title_str = (
        "Endomorphism, 2-Adic, and Solinas Lattice Cryptanalysis of the "
        "Hidden Number Problem on Pairing, Cycle, and Passkey Curves"
    )
    meta = f"""================================================================================
ARXIV SUBMISSION METADATA (READY TO PASTE)
Archive file to upload: arxiv_submission.tar.gz
================================================================================

Title:
{title_str}

Authors:
Ahmad Shadid (BlackBit)

Contact Email:
5@blackbit.sh

Primary Category:
cs.CR (Cryptography and Security)

Optional Cross-List Category:
math.NT (Number Theory)

MSC-class:
94A60, 11G05, 11R18, 11Y16

Comments:
{pages} pages, 7 figures, 5 tables

Abstract ({len(abstract_str)} / 1920 characters):
{abstract_str}
"""
    META_PATH.write_text(meta)
    return len(abstract_str)


def verify_isolated_compile(expected_pages: int) -> int:
    with tempfile.TemporaryDirectory(prefix="arxiv_isolated_") as tmp:
        tmp_dir = Path(tmp)
        with tarfile.open(TAR_PATH, "r:gz") as tf:
            names = tf.getnames()
            expected = ["figures"] + ARXIV_FILES
            if names != expected:
                raise RuntimeError(f"Unexpected archive file list: {names}")
            tf.extractall(tmp_dir, filter="data")

        cmd = [
            "tectonic",
            "--keep-logs",
            "main.tex",
        ]
        proc = subprocess.run(cmd, cwd=tmp_dir, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Isolated arXiv build failed:\n{proc.stdout}\n{proc.stderr}")

        log_txt = (tmp_dir / "main.log").read_text(errors="replace")
        for pat, label in [
            (r"Overfull \\[hv]box.*", "Overfull box"),
            (r"Underfull \\[hv]box.*", "Underfull box"),
            (r"LaTeX Font Warning:.*", "Font warning"),
            (r"LaTeX Warning:.*(?:undefined|multiply-defined).*", "Undefined reference/citation"),
        ]:
            hits = re.findall(pat, log_txt, re.I)
            if hits:
                raise RuntimeError(f"Isolated arXiv build {label}: {hits}")

        pages = get_pdf_pages(tmp_dir / "main.pdf")
        if pages != expected_pages or pages < 20:
            raise RuntimeError(f"Isolated arXiv PDF page mismatch: got {pages}, expected {expected_pages}")
        return pages


def main() -> None:
    expected_pages = get_pdf_pages(HERE / "main.pdf")
    build_sanitized_tarball()
    abs_len = write_arxiv_metadata(expected_pages)
    pages = verify_isolated_compile(expected_pages)
    size_kb = TAR_PATH.stat().st_size / 1024.0
    print(
        f"Packaged and verified standalone arXiv bundle: {TAR_PATH.name} "
        f"({size_kb:.1f} KiB, {pages} pages, abstract {abs_len}/1920 chars, 0 warnings, 0 metadata leaks)."
    )


if __name__ == "__main__":
    main()
