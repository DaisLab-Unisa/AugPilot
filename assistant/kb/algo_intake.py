"""Reads a new algorithm supplied by the user (a folder or a .zip) WITHOUT running any of its code.

It collects the description (README), the license, the requirements and the Python files, and finds the catalog algorithms
that look most like it. The user checks and edits the card before it is saved (kb_user/algorithms.json); the algorithm is
stored as "described": it cannot be launched until it is wired to the runner, and its suitable datasets stay an estimate
(the datasets where its most similar catalog algorithms were measured) until runs replace them.
"""
from __future__ import annotations

import hashlib
import re
import stat
import zipfile
from pathlib import Path
from typing import Any, Dict, List

_LIC = [("MIT", r"\bMIT License\b"), ("Apache-2.0", r"Apache License"), ("BSD", r"\bBSD\b"), ("GPL", r"GNU (Affero )?General Public"),
        ("CC-BY-NC", r"Non-?Commercial")]
_STOP = set("the a an of and or to in for on with is are this that by from as it be can data algorithm method new using use".split())
MAX_READ = 20000
MAX_UNZIPPED_MB = 200       # total size once extracted (zip bomb)
MAX_FILES = 2000
# calls that deserve a look before running the code: a warning, not a security guarantee
FLAGS = [("os.system", r"\bos\.system\s*\("), ("subprocess", r"\bsubprocess\b"), ("socket", r"\bsocket\b"),
         ("requests", r"\brequests\b|\burllib\.request\b|\bhttpx\b"), ("eval", r"(?<![\w.])eval\s*\("), ("exec", r"(?<![\w.])exec\s*\(")]


def check_zip(z: zipfile.ZipFile) -> None:
    """Refuses archives that are too big once extracted, with too many files, symbolic links, absolute paths or .pth files."""
    infos = z.infolist()
    if len(infos) > MAX_FILES:
        raise ValueError(f"the zip file has {len(infos)} entries: at most {MAX_FILES} are accepted")
    if sum(i.file_size for i in infos) > MAX_UNZIPPED_MB * 2 ** 20:
        raise ValueError(f"the zip file is larger than {MAX_UNZIPPED_MB} MB once extracted")
    for i in infos:
        n = i.filename.replace("\\", "/")
        if n.startswith("/") or re.match(r"^[A-Za-z]:", n) or ".." in n.split("/"):
            raise ValueError(f"unsafe path in the zip file: {i.filename!r}")
        if stat.S_ISLNK(i.external_attr >> 16):
            raise ValueError(f"symbolic link in the zip file: {i.filename!r}")
        if n.lower().endswith(".pth"):
            raise ValueError(f".pth file in the zip file (it would run code when Python starts): {i.filename!r}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_file():
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    for f in sorted(x for x in path.rglob("*") if x.is_file() and ".git" not in x.parts):
        h.update(f.relative_to(path).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def code_flags(fs: Dict[str, str]) -> List[str]:
    """'subprocess in train.py', ... for the Python files read: things to look at, not proof of anything."""
    out = []
    for n, t in fs.items():
        if n.startswith("py:"):
            for name, rx in FLAGS:
                if re.search(rx, t):
                    out.append(f"{name} in {n[3:]}")
    return out[:40]


def deduce_modality(fs: Dict[str, str]) -> str:
    """tabular | ts | graph from the signature of augment() and the imports; '' when it cannot tell."""
    code = next((t for n, t in fs.items() if n.endswith("augment.py")), "")
    m = re.search(r"def\s+augment\s*\(([^)]*)\)", code)
    args = [x.split("=")[0].split(":")[0].strip().lower() for x in (m.group(1).split(",") if m else [])]
    allcode = " ".join(fs[n] for n in fs if n.startswith("py:"))
    if re.search(r"\btorch_geometric\b|\bnetworkx\b|\bedge_index\b", allcode) or (args[:1] in (["data"], ["graphs"]) and len(args) == 3):
        return "graph"
    if args[:2] in (["x", "y"],) or re.search(r"\btsaug\b|\btslearn\b|\bsktime\b", allcode):
        return "ts"
    if args[:2] in (["df", "label_col"], ["df", "label"]) or "pandas" in allcode:
        return "tabular"
    return ""


def _words(t: str) -> set:
    return {w for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in _STOP}


def _files(path: Path) -> Dict[str, str]:
    """Name -> text of the small files that matter; zip files are read in memory, nothing is extracted or imported."""
    out: Dict[str, str] = {}
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            check_zip(z)
            for i in z.infolist():
                n = i.filename.rsplit("/", 1)[-1].lower()
                if i.is_dir() or i.file_size > 2_000_000:
                    continue
                if n.endswith(".py"):
                    out["py:" + i.filename] = z.read(i)[:MAX_READ * 5].decode("utf-8", "replace")
                elif n.startswith(("readme", "license", "licence", "copying", "requirements")):
                    out[n] = z.read(i)[:MAX_READ].decode("utf-8", "replace")
        return out
    if not path.is_dir():
        raise ValueError(f"{str(path)!r} is not a folder or a .zip file")
    for f in path.rglob("*"):
        if not f.is_file() or ".git" in f.parts:
            continue
        n = f.name.lower()
        if f.is_symlink() or n.endswith(".pth"):
            raise ValueError(f"symbolic link or .pth file in the folder: {f.relative_to(path).as_posix()!r}")
        if n.endswith(".py") and f.stat().st_size < 2_000_000:
            out["py:" + f.relative_to(path).as_posix()] = f.read_text(encoding="utf-8", errors="replace")[:MAX_READ * 5]
        elif n.startswith(("readme", "license", "licence", "copying", "requirements")) and f.stat().st_size < 2_000_000:
            out[n] = f.read_text(encoding="utf-8", errors="replace")[:MAX_READ]
    return out


def analyze(path: str) -> Dict[str, Any]:
    fs = _files(Path(path))
    readme = next((t for n, t in fs.items() if n.startswith("readme")), "")
    lic_text = next((t for n, t in fs.items() if n.startswith(("license", "licence", "copying"))), "")
    lic = next((name for name, rx in _LIC if re.search(rx, lic_text, re.I)), "declared in the file" if lic_text else "not found")
    req = next((t for n, t in fs.items() if n.startswith("requirements")), "")
    reqs = [re.split(r"[<>=!~\[; ]", l.strip())[0] for l in req.splitlines() if l.strip() and not l.startswith("#")]
    paras = [p.strip() for p in re.split(r"\n\s*\n", re.sub(r"^#.*$", "", readme, flags=re.M)) if len(p.strip()) > 40]
    return {"description": (paras[0] if paras else "")[:400].replace("\n", " "), "license": lic, "requirements": reqs[:30],
            "python_files": sum(1 for n in fs if n.startswith("py:")), "has_readme": bool(readme),
            "runnable": any(n.endswith("augment.py") and re.search(r"def\s+augment\s*\(", t) for n, t in fs.items()),
            "modality": deduce_modality(fs), "code_flags": code_flags(fs), "archive_sha256": sha256(Path(path))}


def install(src: str, key: str, dest_root: Path) -> Path:
    """Copies the folder (or extracts the .zip, refusing paths outside the target) to dest_root/key and returns the folder
    that holds augment.py. Nothing is executed."""
    import shutil
    dest = dest_root / key
    if dest.exists():
        shutil.rmtree(dest)
    p = Path(src)
    if p.is_file() and p.suffix.lower() == ".zip":
        dest.mkdir(parents=True)
        with zipfile.ZipFile(p) as z:
            check_zip(z)
            for i in z.infolist():
                t = (dest / i.filename).resolve()
                if dest.resolve() not in t.parents and t != dest.resolve():
                    raise ValueError(f"unsafe path in the zip file: {i.filename!r}")
            z.extractall(dest)
    else:
        shutil.copytree(p, dest, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        bad = [f for f in dest.rglob("*") if f.is_symlink() or f.name.lower().endswith(".pth")]
        if bad:
            shutil.rmtree(dest)
            raise ValueError(f"symbolic link or .pth file in the folder: {bad[0].name!r}")
    found = sorted(dest.rglob("augment.py"), key=lambda f: len(f.parts))
    return found[0].parent if found else dest


def similar_algorithms(modality: str, text: str, k: int = 3) -> List[Dict[str, Any]]:
    """Catalog algorithms of the modality whose name, strategy and notes share the most words with `text`."""
    from .. import catalog
    q = _words(text)
    sc = []
    for a in catalog.get_catalog(modality)["algorithms"]:
        if a["status"] != "executable":
            continue
        w = _words(" ".join(str(a.get(x) or "") for x in ("name", "strategy", "notes")))
        if q & w:
            sc.append((len(q & w) / (len(w) ** 0.5 or 1), a["key"], a.get("name")))
    sc.sort(reverse=True)
    return [{"algorithm": key, "name": name} for _, key, name in sc[:k]]


def suggested_datasets(modality: str, keys: List[str], limit: int = 5) -> List[str]:
    """Datasets where the similar algorithms were measured with success, best covered first: an estimate, not a measurement."""
    from .store import load_kb, canon_algo
    kb = load_kb()
    if kb is None or not keys:
        return []
    want = {canon_algo(k) for k in keys}
    d = kb.bench[(kb.bench["modality"] == modality) & kb.bench["status"].isin(("SUCCESS", "FALLBACK")) & kb.bench["_algo"].isin(want)]
    return list(d.groupby("dataset")["_algo"].nunique().sort_values(ascending=False).head(limit).index)
