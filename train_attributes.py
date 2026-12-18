"""Мульти-лейбл сеть признаков (цвет/тип волос, борода, очки, лысина, форма бровей, ...) на CelebA.
  python prepare_data.py --celeba data/raw/celeba && python train_attributes.py
Честно: часть признаков CelebA субъективна (Narrow_Eyes, Big_Nose, Oval_Face...) — в отчёте у них будет
невысокий AP. Это ограничение разметки, а не бага. Лицензия CelebA — только некоммерческая."""
import argparse
import csv
import json
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from faceai.config import DATA_DIR, MODELS_DIR
from faceai.data import ALIGNED, eval_tf, train_tf
from faceai.metrics import attribute_report
from faceai.models import AttributeNet, load_ckpt, save_ckpt
from faceai.train_utils import EMA, amp_tools, get_device, seed_everything, step


class AttrCSV(Dataset):
    def __init__(self, rows, names, tf):
        self.rows, self.names, self.tf = rows, names, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        y = torch.tensor([float(r[n]) for n in self.names])
        return self.tf(Image.open(ALIGNED / r["path"]).convert("RGB")), y


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); P, Y = [], []
    for x, y in loader:
        P.append(torch.sigmoid(model(x.to(dev))[0].float()).cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--attrs-csv", default=str(DATA_DIR / "aligned" / "celeba" / "attrs.csv"))
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(MODELS_DIR / "attributes.pt"))
    a = ap.parse_args(); seed_everything(); dev = get_device(); use_amp, scaler = amp_tools(dev)
    with open(a.attrs_csv, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f); names = [c for c in rd.fieldnames if c not in ("path", "split")]; rows = list(rd)
    sp = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    print({k: len(v) for k, v in sp.items()}, f"| признаков: {len(names)}")
    mk = lambda rs, tf, **kw: DataLoader(AttrCSV(rs, names, tf), batch_size=a.batch, num_workers=a.workers,
                                         pin_memory=dev == "cuda", persistent_workers=a.workers > 0, **kw)
    ltr, lva = mk(sp["train"], train_tf(), shuffle=True, drop_last=True), mk(sp["val"], eval_tf())
    pos = np.array([sum(int(r[n]) for r in sp["train"]) for n in names], float)
    pw = torch.tensor(np.clip(np.sqrt((len(sp["train"]) - pos) / np.maximum(pos, 1)), 1.0, 10.0), dtype=torch.float32)
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=pw.to(dev))

    model = AttributeNet(names).to(dev); ema = EMA(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(ltr), pct_start=0.15)
    best = -1
    for ep in range(1, a.epochs + 1):
        model.train(); run = 0.0
        for x, y in ltr:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(dev, dtype=torch.float16, enabled=use_amp):
                out = model(x)[0]
            loss = crit(out.float(), y)
            step(loss, opt, scaler, model); sched.step(); ema.update(model); run += float(loss)
        P, Y = predict(ema.m, lva, dev); rep, ths = attribute_report(P, Y, names)
        print(f"ep {ep:02d} loss {run / len(ltr):.3f} | val mean AP {rep['_mean_ap']:.3f}")
        if rep["_mean_ap"] > best:
            best = rep["_mean_ap"]; cfg = dict(ema.m.cfg, thresholds=ths)   # пороги подобраны на ВАЛИДАЦИИ
            save_ckpt(a.out, ema.m, cfg, {"val_mean_ap": best})
    m, cfg = load_ckpt(a.out, dev)
    P, Y = predict(m, mk(sp["test"], eval_tf()), dev)
    rep, _ = attribute_report(P, Y, names, thresholds=cfg["thresholds"])       # на тесте пороги НЕ подбираем
    json.dump(rep, open(a.out.replace(".pt", "_test_report.json"), "w"), indent=2)
    print("TEST mean AP:", round(rep["_mean_ap"], 3))
    for n in sorted(names, key=lambda k: -rep.get(k, {}).get("ap", 0)):
        if n in rep:
            print(f"  {n:20s} AP {rep[n]['ap']:.3f}  bal.acc {rep[n]['balanced_acc']:.3f}  (доля {rep[n]['prevalence']:.2f})")
