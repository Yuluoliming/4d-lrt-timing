"""Build a clean, lightweight GitHub release staging folder (no big data, no private notes).

Copies only whitelisted public files from E:\4DLRT into E:\4DLRT_release, verifies all frozen
SHA-256 checksums byte-for-byte, checks repo size and file-size caps, and optionally initializes
and pushes the staging directory to https://github.com/Yuluoliming/4d-lrt-timing.git.

Usage (PowerShell from E:\4DLRT):
  python -I scripts/release/export_github_release.py
  python -I scripts/release/export_github_release.py --push
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT.parent / "4DLRT_release"
REMOTE_URL = "https://github.com/Yuluoliming/4d-lrt-timing.git"
MAX_FILE_MB = 25.0

ALLOWED_OUTPUT_EXT = {".json", ".txt", ".sha256", ".patch", ".diff", ".csv"}
EXPLICIT_PUBLIC_MD = {
    "outputs/phase2_exploratory/plan_b/plan_b_numbers.md",
    "outputs/phase3_r6/r6_numbers.md",
}
FORBIDDEN_NAME_PARTS = ("internal_notes", "issue_draft", "issue_concise_final", "issue_final_ready", "r5_resolution_summary", "production_hosts")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_file(src: Path, dst: Path, stats: dict):
    sz = src.stat().st_size
    if sz > MAX_FILE_MB * 1024 * 1024:
        stats["skipped_large"].append((str(src.relative_to(ROOT)), round(sz / 1048576, 2)))
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    stats["count"] += 1
    stats["bytes"] += sz


def should_skip_py(p: Path) -> bool:
    parts = set(p.parts)
    return "__pycache__" in parts or p.suffix in {".pyc", ".pyo"}


def export_tree(out: Path) -> dict:
    if out.exists():
        # Preserve .git if user is updating an already-initialized staging repo
        for child in list(out.iterdir()):
            if child.name == ".git":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    else:
        out.mkdir(parents=True, exist_ok=True)

    stats = {"count": 0, "bytes": 0, "skipped_large": [], "verified_hashes": 0}

    # 1. Release root metadata
    rel_dir = ROOT / "scripts" / "release"
    shutil.copy2(rel_dir / "RELEASE_README.md", out / "README.md")
    shutil.copy2(rel_dir / "RELEASE_LICENSE", out / "LICENSE")
    shutil.copy2(rel_dir / "RELEASE_gitignore", out / ".gitignore")
    shutil.copy2(rel_dir / "RELEASE_gitattributes", out / ".gitattributes")
    stats["count"] += 4
    stats["bytes"] += sum((out / x).stat().st_size for x in ("README.md", "LICENSE", ".gitignore", ".gitattributes"))

    # 2. Core code, configs, scripts, tests (full directory structure, no caches)
    for top in ("src", "configs", "scripts", "tests"):
        base = ROOT / top
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or should_skip_py(p):
                continue
            if p.parent == rel_dir and p.name.startswith("RELEASE_"):
                continue
            copy_file(p, out / p.relative_to(ROOT), stats)

    # 3. Paper sources and vector PDFs (+ compiled main.pdf if under cap)
    paper_base = ROOT / "paper"
    if paper_base.exists():
        for p in sorted(paper_base.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() in {".tex", ".bib", ".pdf", ".sty", ".cls"}:
                copy_file(p, out / p.relative_to(ROOT), stats)

    # 4. Lightweight outputs only (JSON/MD/TXT/SHA256/PATCH/DIFF; skip bulky .npz/.png/tuning dumps)
    out_base = ROOT / "outputs"
    if out_base.exists():
        for p in sorted(out_base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            rel_s = rel.as_posix()
            if p.suffix.lower() not in ALLOWED_OUTPUT_EXT and rel_s not in EXPLICIT_PUBLIC_MD:
                continue
            if any(bad in p.name.lower() for bad in FORBIDDEN_NAME_PARTS):
                continue
            if "figures_final" in rel.parts or "tuning" in rel.parts:
                continue
            if "dd4hep_a3fdbc4_backport_1717.diff" in p.name:
                # Copy neutralised patch to outputs/patches/ (keep original untouched)
                txt = p.read_text(encoding="utf-8", errors="replace")
                txt = re.sub(r"\[OFFSET-4D backport[^\]]*\]", "[Backport of AIDASoft/DD4hep#1717]", txt)
                dst = out / "outputs" / "patches" / p.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(txt, encoding="utf-8")
                stats["count"] += 1
                stats["bytes"] += dst.stat().st_size
                continue
            copy_file(p, out / rel, stats)

    # 5. Verify all frozen code & protocol hashes byte-for-byte
    prereg2 = ROOT / "configs" / "prereg_phase2_v1.json"
    if prereg2.exists():
        meta = json.loads(prereg2.read_text(encoding="utf-8"))
        for rel_s, want in meta.get("frozen_code_sha256", {}).items():
            got = sha256(out / rel_s)
            assert got == want, f"Frozen code SHA mismatch after copy: {rel_s} ({got} != {want})"
            stats["verified_hashes"] += 1
    for must_match in (
        "configs/prereg_v3_1.json",
        "configs/prereg_phase2_v1.json",
        "outputs/phase1/phase1_metrics.json",
        "outputs/phase2/phase2_metrics.json",
        "outputs/phase2/phase2_provenance_SHA256SUMS.txt",
    ):
        src = ROOT / must_match
        dst = out / must_match
        if src.exists():
            assert dst.exists(), f"Missing required release file: {must_match}"
            assert sha256(src) == sha256(dst), f"SHA mismatch on {must_match}"
            stats["verified_hashes"] += 1

    # 6. Sanity check: zero forbidden directories or private leaks
    for forbidden in (".wsl", ".venv", ".cache", "data", "prompts", "reviews", ".agents"):
        assert not (out / forbidden).exists(), f"Forbidden dir leaked: {forbidden}"

    return stats


def verify_git_blobs(out: Path):
    """Ensure the raw bytes stored inside Git HEAD match frozen disk files byte-for-byte."""
    targets = [
        "configs/prereg_v3_1.json",
        "configs/prereg_phase2_v1.json",
        "outputs/phase1/phase1_metrics.json",
        "outputs/phase2/phase2_metrics.json",
        "outputs/phase2/phase2_provenance_SHA256SUMS.txt",
    ]
    prereg2 = ROOT / "configs" / "prereg_phase2_v1.json"
    if prereg2.exists():
        meta = json.loads(prereg2.read_text(encoding="utf-8"))
        targets.extend(meta.get("frozen_code_sha256", {}).keys())
    checked = 0
    for rel_s in targets:
        src = ROOT / rel_s
        if not src.exists():
            continue
        want = sha256(src)
        blob = subprocess.run(["git", "cat-file", "-p", f"HEAD:{rel_s}"], cwd=out, capture_output=True, check=True).stdout
        got = hashlib.sha256(blob).hexdigest()
        assert got == want, f"Git blob SHA-256 mismatch (EOL conversion?): {rel_s} ({got} != {want})"
        checked += 1
    print(f"[OK] Verified {checked}/{checked} Git HEAD blobs match frozen SHA-256 byte-for-byte.")


def run_git_push(out: Path, message: str):
    def run(cmd):
        print(f">>> {' '.join(cmd)}")
        subprocess.run(cmd, cwd=out, check=True)

    if not (out / ".git").exists():
        run(["git", "init", "-b", "main"])
        run(["git", "remote", "add", "origin", REMOTE_URL])
    # Disable autocrlf locally and re-stage cached index so .gitattributes (* -text)
    # re-stores every blob with exact original bytes (preventing CRLF -> LF hash drift).
    run(["git", "config", "core.autocrlf", "false"])
    has_head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=out, capture_output=True).returncode == 0
    if has_head:
        run(["git", "rm", "-r", "--cached", "--quiet", "."])
    run(["git", "add", "-A"])
    status = subprocess.run(["git", "status", "--short"], cwd=out, capture_output=True, text=True, check=True)
    if status.stdout.strip():
        run(["git", "commit", "-m", message])
    else:
        print("Nothing new to commit.")
    verify_git_blobs(out)
    run(["git", "push", "-u", "origin", "main"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--push", action="store_true", help="Initialize git (if needed), commit, and push to GitHub.")
    ap.add_argument("--message", default="Initial code, frozen protocols, and manuscript release")
    args = ap.parse_args()

    stats = export_tree(args.out)
    mb = stats["bytes"] / 1048576.0
    print(f"[OK] Exported {stats['count']} files ({mb:.2f} MB) to {args.out}")
    print(f"[OK] Verified {stats['verified_hashes']} frozen SHA-256 checksums byte-for-byte.")
    if stats["skipped_large"]:
        print(f"[INFO] Skipped {len(stats['skipped_large'])} files > {MAX_FILE_MB} MB: {stats['skipped_large'][:5]}")

    if args.push:
        run_git_push(args.out, args.message)
    else:
        print("\nNext step (review staged folder, then push):")
        print(f"  python -I scripts/release/export_github_release.py --push")


if __name__ == "__main__":
    main()
