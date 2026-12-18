"""Возраст (точные метки + интервалы FairFace) и пол. Опционально — «внешний вид» по FairFace (--race-weight > 0).
  python train_age_gender.py --epochs 30
Данные: сначала prepare_data.py для UTKFace/FairFace/(IMDB-WIKI, AgeDB через --csv).
Отчёт по ТЕСТУ печатается один раз в конце; лучший чекпоинт выбирается по ВАЛИДАЦИИ."""
import argparse
import json
import time
import torch
from torch.utils.data import DataLoader
from faceai.config import MODELS_DIR
from faceai.data import FaceAttrDataset, age_balanced_sampler, eval_tf, load_manifests, train_tf
from faceai.losses import age_loss, ce_masked, expected_age
from faceai.metrics import age_gender_report, score_for_selection
from faceai.models import AgeGenderNet, save_ckpt
from faceai.train_utils import EMA, amp_tools, get_device, seed_everything, step


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    P = {"age": [], "gp": [], "lo": [], "hi": [], "g": [], "race": [], "rp": []}
    for img, lo, hi, g, r in loader:
        out = model(img.to(device))
        P["age"].append(expected_age(out[0]).cpu()); P["gp"].append(torch.softmax(out[1].float(), 1).cpu())
        if len(out) > 2:
            P["rp"].append(out[2].argmax(1).cpu())
        P["lo"].append(lo); P["hi"].append(hi); P["g"].append(g); P["race"].append(r)
    cat = lambda k: torch.cat(P[k]).numpy()
    return cat("age"), cat("gp"), cat("lo"), cat("hi"), cat("g"), cat("race"), (cat("rp") if P["rp"] else None)


def report(model, rows, loader, device):
    age, gp, lo, hi, g, race, rp = evaluate(model, loader, device)
    return age_gender_report(age, gp, lo, hi, g, [r["source"] for r in rows], rp, race if rp is not None else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=None, help="например: utkface fairface imdb")
    ap.add_argument("--backbone", default="efficientnet_b2")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gender-weight", type=float, default=1.0)
    ap.add_argument("--race-weight", type=float, default=0.0, help=">0 включает голову FairFace-«внешнего вида»")
    ap.add_argument("--out", default=str(MODELS_DIR / "age_gender.pt"))
    a = ap.parse_args()
    seed_everything(); dev = get_device(); use_amp, scaler = amp_tools(dev)

    tr, va, te = (load_manifests(s, a.sources) for s in ("train", "val", "test"))
    print(f"train {len(tr)} | val {len(va)} | test {len(te)}")
    assert tr and va, "пусто — сначала запусти prepare_data.py"
    mk = lambda rows, tf, **kw: DataLoader(FaceAttrDataset(rows, tf), batch_size=a.batch, num_workers=a.workers,
                                           pin_memory=dev == "cuda", persistent_workers=a.workers > 0, **kw)
    ltr = mk(tr, train_tf(), sampler=age_balanced_sampler(tr), drop_last=True)
    lva, lte = mk(va, eval_tf()), (mk(te, eval_tf()) if te else None)

    n_race = 7 if a.race_weight > 0 else 0
    model = AgeGenderNet(a.backbone, n_race).to(dev)
    ema = EMA(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(ltr), pct_start=0.15)

    best = 1e9
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for img, lo, hi, g, r in ltr:
            img, lo, hi, g, r = (t.to(dev, non_blocking=True) for t in (img, lo, hi, g, r))
            with torch.autocast(dev, dtype=torch.float16, enabled=use_amp):
                out = model(img)
            loss = age_loss(out[0], lo, hi) + a.gender_weight * ce_masked(out[1], g)
            if n_race:
                loss = loss + a.race_weight * ce_masked(out[2], r)
            step(loss, opt, scaler, model); sched.step(); ema.update(model); run += float(loss)
        rep = report(ema.m, va, lva, dev); sc = score_for_selection(rep)
        ex = rep.get("age_exact", {}); gd = rep.get("gender", {})
        print(f"ep {ep:02d} loss {run / len(ltr):.3f} | val MAE(exact) {ex.get('mae', float('nan')):.2f} "
              f"bucket {rep.get('age_bucket', {}).get('hit', float('nan')):.3f} gender {gd.get('acc', float('nan')):.3f} "
              f"| {time.time() - t0:.0f}s")
        if sc < best:
            best = sc; save_ckpt(a.out, ema.m, ema.m.cfg, {"val": rep}); print("   ↳ сохранено лучшее")
    if lte:
        from faceai.models import load_ckpt
        m, _ = load_ckpt(a.out, dev)
        final = report(m, te, lte, dev)
        Path_out = a.out.replace(".pt", "_test_report.json")
        json.dump(final, open(Path_out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(json.dumps({k: final[k] for k in final if k in ("age_exact", "age_bucket", "gender", "race")}, indent=2))
        print("полный отчёт (по группам):", Path_out)
