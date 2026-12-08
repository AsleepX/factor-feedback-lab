"""Verify final evidence, build the Chinese PDF with XeLaTeX, and package its sources."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/期末论文"
SOURCE = DOCS / "课程报告单栏版"
REPORT = "基于沪深300的多智能体因子研究与调仓决策（课程报告单栏版）.pdf"
BUNDLE = "期末论文_课程报告单栏版_LaTeX源码.zip"


def package(source, output):
    files = sorted(p for p in source.rglob("*") if p.is_file() and (p.suffix in {".tex", ".bib", ".md"}
                   or (p.is_relative_to(source / "figures") and p.suffix in {".pdf", ".json"})))
    with zipfile.ZipFile(output, "w") as archive:
        for path in files:
            info = zipfile.ZipInfo(path.relative_to(source).as_posix())
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())
    with zipfile.ZipFile(output) as archive:
        for name in archive.namelist():
            if archive.read(name) != (source / name).read_bytes():
                raise ValueError(f"Source bundle differs at {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, default=SOURCE)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--deepseek-results", type=Path, help="default: deepseek-v4.1-flash under --results")
    parser.add_argument("--output", type=Path, default=DOCS)
    args = parser.parse_args()
    source, out = args.paper.resolve(), args.output.resolve()
    if out.is_relative_to(source):
        parser.error("keep the output directory outside the LaTeX source tree")
    subprocess.run([sys.executable, ROOT / "scripts/verify_paper_numbers.py", "--check",
                    "--paper", source, "--results", args.results.resolve()], check=True)
    secondary = args.deepseek_results or args.results / "deepseek-v4.1-flash"
    subprocess.run([sys.executable, ROOT / "scripts/compare_v3_models.py", "--check",
                    "--astra", args.results.resolve(), "--deepseek", secondary.resolve(),
                    "--output", source / "sections/v3-model-comparison.tex"], check=True)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".factorlab-tex-", dir=out) as tmp:
        stage = Path(tmp)
        build = stage / "source"
        shutil.copytree(source, build)
        subprocess.run(["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                       cwd=build, check=True)
        log = (build / "main.log").read_text(errors="replace").splitlines()
        issues = [line for line in log if re.search(r"Missing character:|Overfull \\[hv]box|"
                  r"(?:LaTeX|Package [\w.-]+) Warning:|undefined references", line, re.IGNORECASE)]
        blg = (build / "main.blg").read_text(errors="replace").splitlines()
        issues += [line for line in blg if line.startswith("Warning--")]
        if issues:
            raise ValueError("Typesetting or bibliography issues:\n" + "\n".join(issues))
        package(source, stage / BUNDLE)
        (build / "main.pdf").replace(out / REPORT)
        (stage / BUNDLE).replace(out / BUNDLE)
    print(out / REPORT)
    print(out / BUNDLE)


if __name__ == "__main__":
    main()
