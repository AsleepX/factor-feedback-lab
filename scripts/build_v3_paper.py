"""Verify final evidence, build the Chinese PDF with XeLaTeX, and package its sources."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

if __package__:
    from .verify_v3_project import check_study_sources
    from .v3_matrix import STUDIES
else:
    from verify_v3_project import check_study_sources
    from v3_matrix import STUDIES

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/期末论文"
SOURCE = DOCS / "课程报告单栏版"
REPORT = "基于沪深300的多智能体因子研究与调仓决策（课程报告单栏版）.pdf"
BUNDLE = "期末论文_课程报告单栏版_LaTeX源码.zip"


def sources(source):
    return sorted(p for p in source.rglob("*") if p.is_file() and (p.suffix in {".tex", ".bib", ".md"}
                   or (p.is_relative_to(source / "figures") and p.suffix in {".pdf", ".json"})))


def package(source, output):
    with zipfile.ZipFile(output, "w") as archive:
        for path in sources(source):
            info = zipfile.ZipInfo(path.relative_to(source).as_posix())
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())
    verify_bundle(source, output)


def verify_bundle(source, output):
    with zipfile.ZipFile(output) as archive:
        if set(archive.namelist()) != {p.relative_to(source).as_posix() for p in sources(source)}:
            raise ValueError("Source file inventory changed during the build")
        for name in archive.namelist():
            if archive.read(name) != (source / name).read_bytes():
                raise ValueError(f"Source bundle differs at {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, default=SOURCE)
    parser.add_argument("--results", type=Path, default=ROOT / "results/deepseek-v4.1-flash")
    parser.add_argument("--compare-results", type=Path, help="optional second model archive root for cross-model comparison")
    parser.add_argument("--project-receipt", type=Path, default=ROOT / "docs/verification-receipt-sampling.json")
    parser.add_argument("--output", type=Path, default=DOCS)
    args = parser.parse_args()
    source, out = args.paper.resolve(), args.output.resolve()
    if out.is_relative_to(source):
        parser.error("keep the output directory outside the LaTeX source tree")
    roots_to_check = [args.results, args.compare_results] if args.compare_results else [args.results]
    check_study_sources(args.project_receipt, [base/name for base in roots_to_check
                                              for name, _, _ in STUDIES])
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".factorlab-tex-", dir=out) as tmp:
        stage = Path(tmp)
        snapshot, build = stage / "source", stage / "compile"
        shutil.copytree(source, snapshot)
        subprocess.run([sys.executable, ROOT / "scripts/verify_paper_numbers.py", "--check",
                        "--paper", snapshot, "--results", args.results.resolve()], check=True)
        if args.compare_results:
            subprocess.run([sys.executable, ROOT / "scripts/compare_v3_models.py", "--check",
                            "--reference", args.results.resolve(), "--challenger", args.compare_results.resolve(),
                            "--output", snapshot / "sections/v3-model-comparison.tex"], check=True)
        shutil.copytree(snapshot, build)
        subprocess.run(["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                       cwd=build, check=True)
        log = (build / "main.log").read_text(errors="replace").splitlines()
        issues = [line for line in log if re.search(r"Missing character:|Overfull \\[hv]box|"
                  r"(?:LaTeX|Package [\w.-]+) Warning:|undefined references", line, re.IGNORECASE)]
        blg = (build / "main.blg").read_text(errors="replace").splitlines()
        issues += [line for line in blg if line.startswith("Warning--")]
        if issues:
            raise ValueError("Typesetting or bibliography issues:\n" + "\n".join(issues))
        package(snapshot, stage / BUNDLE)
        verify_bundle(source, stage / BUNDLE)
        (build / "main.pdf").replace(out / REPORT)
        (stage / BUNDLE).replace(out / BUNDLE)
    print(out / REPORT)
    print(out / BUNDLE)


if __name__ == "__main__":
    main()
