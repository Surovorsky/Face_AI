"""Выравнивает лица (MediaPipe -> 5 точек -> 112x112) и пишет манифесты.
Делать ОДИН раз: после этого обучение видит ровно те же кропы, что и камера.

Примеры:
  python prepare_data.py --utk data/raw/UTKFace
  python prepare_data.py --fairface data/raw/fairface        # папка с fairface_label_{train,val}.csv и картинками
  python prepare_data.py --csv labels.csv --csv-root data/raw/agedb --name agedb --force-split test
  python prepare_data.py --celeba data/raw/celeba            # img_align_celeba/, list_attr_celeba.txt, list_eval_partition.txt
  python prepare_data.py --lfw data/raw/lfw-deepfunneled     # для eval_embedder.py
"""
import argparse
import csv
import multiprocessing as mp
from pathlib import Path
from tqdm import tqdm
from faceai import parsers as P
from faceai.align import align_face, landmarks5_from_mesh
from faceai.config import DATA_DIR, PHENO_ATTRS
from faceai.imgio import imread, imwrite

_mesh = None


def _init():
    global _mesh
    from faceai.mesh import MeshLandmarker
    _mesh = MeshLandmarker()


def _work(job):
    src, dst = job
    img = imread(src)
    if img is None:
        return dst, False
    lm = _mesh(img, pad=0.25)           # поля нужны, т.к. многие датасеты — тугие кропы
    if lm is None:
        return dst, False
    try:
        out = align_face(img, landmarks5_from_mesh(lm))
    except ValueError:
        return dst, False
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    return dst, bool(imwrite(dst, out))


def run_jobs(jobs, workers, desc):
    ctx = mp.get_context("spawn")
    ok = set()
    with ctx.Pool(workers, initializer=_init) as pool:
        for dst, good in tqdm(pool.imap_unordered(_work, jobs, chunksize=64), total=len(jobs), desc=desc):
            if good:
                ok.add(dst)
    print(f"{desc}: выровнено {len(ok)}/{len(jobs)} ({100 * len(ok) / max(len(jobs), 1):.1f}%)")
    return ok


def write_manifest(out_root, source, rows):
    d = Path(out_root) / source
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["path", "source", "split", "age_lo", "age_hi", "gender", "race"])
        w.writeheader()
        w.writerows(rows)
    print(f"манифест: {d / 'manifest.csv'} ({len(rows)} строк)")


def do_utk(a, out):
    files = sorted(Path(a.utk).rglob("*.jpg"))[: a.limit or None]
    items = []
    for f in files:
        m = P.parse_utk_name(f.name)
        if m:
            items.append((f, m))
    jobs = [(str(f), str(out / "utkface" / f"{f.stem[:60]}.jpg")) for f, _ in items]
    ok = run_jobs(jobs, a.workers, "UTKFace")
    rows = []
    for (f, (age, g, race)), (_, dst) in zip(items, jobs):
        if dst in ok:
            rows.append({"path": f"utkface/{Path(dst).name}", "source": "utkface", "split": a.force_split or P.hash_split(f.name),
                         "age_lo": age, "age_hi": age, "gender": g, "race": race})
    write_manifest(out, "utkface", rows)


def do_fairface(a, out):
    root = Path(a.fairface)
    jobs, meta = [], []
    for split in ("train", "val"):
        csvp = root / f"fairface_label_{split}.csv"
        if not csvp.exists():
            print("нет", csvp); continue
        with open(csvp, newline="", encoding="utf-8") as f:
            for r in list(csv.DictReader(f))[: a.limit or None]:
                lo, hi = P.parse_fairface_age(r["age"])
                # val FairFace -> test (честная оценка); из train берём 5% в val
                sp = "test" if split == "val" else ("val" if P.hash_split(r["file"], 5, 0) == "val" else "train")
                dst = out / "fairface" / split / Path(r["file"]).name
                jobs.append((str(root / r["file"]), str(dst)))
                meta.append((dst, sp, lo, hi, P.parse_fairface_gender(r["gender"]), P.parse_fairface_race(r["race"])))
    ok = run_jobs(jobs, a.workers, "FairFace")
    rows = [{"path": f"fairface/{d.parent.name}/{d.name}", "source": "fairface", "split": sp, "age_lo": lo,
             "age_hi": hi, "gender": g, "race": r} for d, sp, lo, hi, g, r in meta if str(d) in ok]
    write_manifest(out, "fairface", rows)


def do_csv(a, out):
    root = Path(a.csv_root)
    jobs, meta = [], []
    with open(a.csv, newline="", encoding="utf-8") as f:
        for r in list(csv.DictReader(f))[: a.limit or None]:
            age = int(float(r["age"]))
            dst = out / a.name / (Path(r["path"]).stem[:60] + ".jpg")
            jobs.append((str(root / r["path"]), str(dst)))
            sp = a.force_split or r.get("split") or P.hash_split(r["path"])
            meta.append((dst, sp, age, P.parse_gender_any(r.get("gender", -1)), int(r.get("race", -1) or -1)))
    ok = run_jobs(jobs, a.workers, a.name)
    rows = [{"path": f"{a.name}/{d.name}", "source": a.name, "split": sp, "age_lo": age, "age_hi": age,
             "gender": g, "race": rc} for d, sp, age, g, rc in meta if str(d) in ok]
    write_manifest(out, a.name, rows)


def do_celeba(a, out):
    root = Path(a.celeba)
    lines = (root / "list_attr_celeba.txt").read_text().splitlines()
    names = lines[1].split()
    idx = [names.index(n) for n in PHENO_ATTRS]
    parts = {l.split()[0]: int(l.split()[1]) for l in (root / "list_eval_partition.txt").read_text().splitlines()}
    jobs, meta = [], []
    for l in lines[2:][: a.limit or None]:
        t = l.split(); fn = t[0]; vals = t[1:]
        dst = out / "celeba" / fn
        jobs.append((str(root / "img_align_celeba" / fn), str(dst)))
        meta.append((fn, ["train", "val", "test"][parts[fn]], [1 if vals[i] == "1" else 0 for i in idx]))
    ok = run_jobs(jobs, a.workers, "CelebA")
    d = out / "celeba"; d.mkdir(parents=True, exist_ok=True)
    with open(d / "attrs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["path", "split"] + PHENO_ATTRS)
        for fn, sp, v in meta:
            if str(d / fn) in ok:
                w.writerow([f"celeba/{fn}", sp] + v)
    print("атрибуты:", d / "attrs.csv")


def do_lfw(a, out):
    root = Path(a.lfw)
    files = sorted(root.rglob("*.jpg"))[: a.limit or None]
    jobs = [(str(f), str(out / "lfw" / f.parent.name / f.name)) for f in files]
    run_jobs(jobs, a.workers, "LFW")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA_DIR / "aligned"))
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0, help="для быстрой проверки: взять только N файлов")
    ap.add_argument("--force-split", choices=["train", "val", "test"], default=None)
    for k in ("utk", "fairface", "celeba", "lfw", "csv", "csv_root", "name"):
        ap.add_argument(f"--{k.replace('_', '-')}")
    a = ap.parse_args()
    out = Path(a.out)
    if a.utk: do_utk(a, out)
    if a.fairface: do_fairface(a, out)
    if a.csv: do_csv(a, out)
    if a.celeba: do_celeba(a, out)
    if a.lfw: do_lfw(a, out)
