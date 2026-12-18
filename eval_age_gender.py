"""Честная оценка возраста/пола на тесте + разрез по группам (источник, пол, декада возраста).
  python eval_age_gender.py --model models/age_gender                       # новая модель
  python eval_age_gender.py --model models/pt/age_gen_eth.pt --legacy      # старая модель v2 для сравнения
Лучше всего оценивать на наборе, который НЕ участвовал в обучении (например AgeDB: prepare_data.py --csv ... --force-split test)."""
import argparse
import json
from pathlib import Path
import numpy as np
from faceai.data import load_manifests
from faceai.imgio import imread
from faceai.metrics import age_gender_report
from faceai.runtime import AgeGender

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--split", default="test"); ap.add_argument("--sources", nargs="*")
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    rows = load_manifests(a.split, a.sources)
    assert rows, "манифесты пусты — запусти prepare_data.py"
    net = AgeGender(a.model, legacy=a.legacy)
    ages, gps, rps = [], [], []
    for i in range(0, len(rows), a.batch):
        out = net([imread(r["path"]) for r in rows[i:i + a.batch]])
        ages.append(out["age"]); gps.append(out["gender_prob"])
        if out["race_prob"] is not None:
            rps.append(out["race_prob"].argmax(1))
    g = lambda k: np.array([r[k] for r in rows])
    # у старой модели порядок рас мог отличаться от FairFace — расу сравниваем только у новой модели
    rep = age_gender_report(np.concatenate(ages), np.concatenate(gps), g("age_lo"), g("age_hi"), g("gender"),
                            [r["source"] for r in rows], np.concatenate(rps) if rps and not a.legacy else None, g("race"))
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    Path("reports").mkdir(exist_ok=True)
    json.dump(rep, open(f"reports/age_gender_{Path(a.model).stem}{'_legacy' if a.legacy else ''}.json", "w"), indent=2)
