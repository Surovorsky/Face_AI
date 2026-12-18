"""Честная оценка эмбеддера по протоколу LFW (10 фолдов) -> ROC/EER/TAR@FAR и пороги для FaceDB.
  python eval_embedder.py --model models/embedder --lfw-dir data/aligned/lfw --pairs pairs.txt
  python eval_embedder.py --model models/embedder_v2.pt --legacy ...      # сравнить со старым триплет-эмбеддером
  python eval_embedder.py --model w600k_r50.onnx ...                      # предобученный ArcFace (insightface)"""
import argparse
import json
from pathlib import Path
from faceai.imgio import imread
from faceai.runtime import Embedder
from faceai.verification import parse_lfw_pairs, verification_report


def lfw_eval(embedder, lfw_dir, pairs_path, batch=128):
    pairs = parse_lfw_pairs(pairs_path, lfw_dir)
    paths = sorted({p for a, b, _, _ in pairs for p in (a, b) if Path(p).exists()})
    embs = {}
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        imgs = [imread(p) for p in chunk]
        for p, e in zip(chunk, embedder(imgs)):
            embs[p] = e
    sims, same, folds, skipped = [], [], [], 0
    for a, b, s, f in pairs:
        if a in embs and b in embs:
            sims.append(float(embs[a] @ embs[b])); same.append(s); folds.append(f)
        else:
            skipped += 1                                  # лицо не нашлось при выравнивании
    rep = verification_report(sims, same, folds)
    rep["skipped_pairs"] = skipped
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--lfw-dir", required=True); ap.add_argument("--pairs", required=True)
    a = ap.parse_args()
    rep = lfw_eval(Embedder(a.model, legacy=a.legacy), a.lfw_dir, a.pairs)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"\n→ для FaceDB: t_match≈{rep['thr@far0.001']:.2f} (FAR 1e-3), t_new≈{rep['thr@far0.01']:.2f} (FAR 1e-2) "
          f"— серая зона между ними. Проверь ещё на СВОИХ данных.")
    Path("reports").mkdir(exist_ok=True)
    json.dump(rep, open(f"reports/embedder_{Path(a.model).stem}.json", "w"), indent=2)
