"""Validate the v3 software before collecting either model's formal samples."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import factorlab
from factorlab.experiment import digest, read
from factorlab.v3.config import seal, sha256_file, study_source_hashes, unseal, validate

WINDOW_CONFIGS = ("v3_w1_crash.json", "v3_w2_shift.json", "v3_w3_main.json")


def project_sources(root):
    files = [root / "pyproject.toml", root / "docs/V3_ARCHITECTURE_DESIGN.md",
             root / "docs/期末论文/课程报告单栏版/figures/fig_architecture_v3.tex"]
    for pattern in ("src/factorlab/**/*.py", "scripts/*.py", "configs/*.json", "tests/*.py"):
        files.extend(root.glob(pattern))
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(files)}


def check_receipt(path, root=ROOT):
    record = unseal(path)
    legacy = {name: sha256_file(root / "results" / name / "verification.json")
              for name in ("first-run", "autoresearch-v2")}
    if (record.get("protocol") != "phase7-project-v1" or record.get("passed") is not True
            or record.get("formal_model_calls") != 0 or type(record.get("tests_passed")) is not int
            or record["tests_passed"] < 1 or record.get("legacy_locked_sources") != 8
            or record.get("legacy_replays") != legacy):
        raise ValueError("Incomplete Phase 7 project receipt")
    sources = project_sources(root)
    if record.get("sources") != sources or record.get("source_digest") != digest(sources):
        raise ValueError("Phase 7 project receipt differs from the current sources")
    if record.get("study_sources") != study_source_hashes(root / "src/factorlab"):
        raise ValueError("Phase 7 receipt differs from the registered study code")
    return record


def run_checked(argv, log, env):
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run([sys.executable, *map(str, argv)], cwd=ROOT, env=env,
                                stdout=stream, stderr=subprocess.STDOUT)
    contents = log.read_text(encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"{' '.join(map(str, argv[:3]))} failed:\n" + "\n".join(contents.splitlines()[-45:]))
    return contents


def check_study_sources(receipt, directories, root=ROOT):
    project = check_receipt(receipt, root)
    accepted = digest(project)
    if not project.get("study_sources"):
        raise ValueError("Missing the accepted project's study source hashes")
    for directory in directories:
        archived = unseal(directory / "manifest.json")
        if archived.get("project_sha256") != accepted or archived["source_sha256"] != project["study_sources"]:
            raise ValueError(f"{directory}: evidence predates or differs from the accepted project")


def verify(data, output):
    if Path(factorlab.__file__).resolve().parent != ROOT / "src/factorlab":
        raise ValueError("The imported factorlab package does not belong to this checkout")
    sources = project_sources(ROOT)
    for name in WINDOW_CONFIGS:
        validate(read(ROOT / "configs" / name))
    legacy = ROOT / "results" / "autoresearch-v2"
    locked = {**read(legacy / "manifest.json")["research_code"], **read(legacy / "execution-code.json")}
    if len(locked) != 8 or any(sources.get("src/factorlab/" + k) != v for k, v in locked.items()):
        raise ValueError("Legacy source locks differ from the v2 research or execution archive")
    env = {**os.environ, "PYTHONHASHSEED": "0", "QLIB_DATA_DIR": str(data)}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    # Provider tests use test doubles; legacy commands only consume archived responses.
    with TemporaryDirectory(prefix="factorlab-project-gate-") as tmp:
        stage = Path(tmp)
        report = run_checked(["-m", "unittest", "discover", "-s", "tests", "-v"], stage/"tests.log", env)
        count = re.search(r"^Ran (\d+) tests? in ", report, re.MULTILINE)
        if not count or not re.search(r"^OK$", report, re.MULTILINE):
            raise ValueError("Expected the full test suite to pass without skips")
        checks = {}
        for archive, cmd in (("first-run", ["-m", "factorlab.replay"]),
                             ("autoresearch-v2", ["-m", "factorlab.autoresearch", "replay"])):
            evidence, destination = ROOT / "results" / archive, stage / archive
            run_checked([*cmd, "--evidence", evidence, "--data", data, "--output", destination],
                        stage / (archive + ".log"), env)
            if read(destination / "verification.json") != read(evidence / "verification.json"):
                raise ValueError(f"Fresh legacy verification differs from the archived proof for {archive}")
            checks[archive] = sha256_file(destination / "verification.json")
    if sources != project_sources(ROOT):
        raise ValueError("Project files changed while verification was running")
    result = seal({"protocol": "phase7-project-v1", "passed": True, "formal_model_calls": 0,
                   "tests_passed": int(count.group(1)), "legacy_locked_sources": len(locked),
                   "legacy_replays": checks, "source_digest": digest(sources), "sources": sources,
                   "study_sources": study_source_hashes(ROOT / "src/factorlab")})
    output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", dir=output.parent, delete=False, encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    Path(stream.name).replace(output)
    return result["data"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=os.getenv("QLIB_DATA_DIR"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="write the engineering verification receipt after all checks pass")
    mode.add_argument("--check", type=Path, help="verify an existing receipt against the current source tree")
    args = p.parse_args()
    if not args.check and not args.data:
        p.error("set QLIB_DATA_DIR or pass --data to replay the two legacy regression archives")
    record = check_receipt(args.check) if args.check else verify(args.data.resolve(), args.output.resolve())
    print(f"Phase 7 project verified: {record['tests_passed']} tests; two legacy replays; "
          f"project SHA-256 {record['source_digest']}")


if __name__ == "__main__":
    main()
