"""Эмоции на FER-2013: апскейл до 96px, веса классов, macro-F1 и матрица ошибок.
Ожидается: data/fer2013/{train,test}/<angry|disgust|fear|happy|sad|surprise|neutral>/*.png
Честно: потолок FER-2013 около 65–70% из-за шума разметки; для большего нужны FER+/AffectNet/RAF-DB.
Валидация берётся из train (10%), test трогаем один раз в конце."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from faceai.config import EMOTION_SIZE, EMOTIONS, MEAN, MODELS_DIR, STD
from faceai.data import eval_tf
from faceai.metrics import multiclass_report
from faceai.models import EmotionNet, load_ckpt, save_ckpt
from faceai.train_utils import EMA, amp_tools, get_device, seed_everything, step

EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def scan(root):
    """Порядок классов задаём сами (config.EMOTIONS), а не алфавитом, как ImageFolder."""
    return [(str(p), i) for i, n in enumerate(EMOTIONS) for p in sorted((Path(root) / n).glob("*"))
            if p.suffix.lower() in EXT]


class Folder(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def split_val(items, frac=0.1, seed=0):
    rng = np.random.default_rng(seed); tr, va = [], []
    for c in range(len(EMOTIONS)):
        cls = [it for it in items if it[1] == c]
        rng.shuffle(cls); k = int(len(cls) * frac)
        va += cls[:k]; tr += cls[k:]
    return tr, va


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(dev))[0].argmax(1).cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fer2013")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(MODELS_DIR / "emotion.pt"))
    a = ap.parse_args(); seed_everything(); dev = get_device(); use_amp, scaler = amp_tools(dev)
    tr, va = split_val(scan(Path(a.data) / "train")); te = scan(Path(a.data) / "test")
    print(f"train {len(tr)} | val {len(va)} | test {len(te)}"); assert tr
    # сильнее геометрия: выровненные кропы с камеры шире, чем «тугие» кропы FER
    tf_train = T.Compose([T.Grayscale(3), T.Resize((EMOTION_SIZE, EMOTION_SIZE)), T.RandomHorizontalFlip(),
                          T.RandomAffine(12, (0.08, 0.08), (0.85, 1.15)), T.ColorJitter(0.3, 0.3),
                          T.ToTensor(), T.Normalize(MEAN, STD), T.RandomErasing(0.2)])
    mk = lambda items, tf, **kw: DataLoader(Folder(items, tf), batch_size=a.batch, num_workers=a.workers,
                                            pin_memory=dev == "cuda", persistent_workers=a.workers > 0, **kw)
    ltr, lva = mk(tr, tf_train, shuffle=True, drop_last=True), mk(va, eval_tf(EMOTION_SIZE, True))
    cnt = Counter(y for _, y in tr)
    w = torch.tensor([1.0 / np.sqrt(cnt[c]) for c in range(len(EMOTIONS))], dtype=torch.float32)
    crit = torch.nn.CrossEntropyLoss(weight=(w / w.mean()).to(dev), label_smoothing=0.1)

    model = EmotionNet(size=EMOTION_SIZE).to(dev); ema = EMA(model)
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
        yt, yp = predict(ema.m, lva, dev); r = multiclass_report(yt, yp, len(EMOTIONS), EMOTIONS)
        print(f"ep {ep:02d} loss {run / len(ltr):.3f} | val acc {r['acc']:.3f} macro-F1 {r['macro_f1']:.3f}")
        if r["macro_f1"] > best:
            best = r["macro_f1"]; save_ckpt(a.out, ema.m, ema.m.cfg, {"val_macro_f1": best})
    if te:
        m, _ = load_ckpt(a.out, dev)
        yt, yp = predict(m, mk(te, eval_tf(EMOTION_SIZE, True)), dev)
        r = multiclass_report(yt, yp, len(EMOTIONS), EMOTIONS)
        print(f"TEST acc {r['acc']:.3f} macro-F1 {r['macro_f1']:.3f}\nF1 по классам: {r['f1']}")
        json.dump(r, open(a.out.replace(".pt", "_test_report.json"), "w"), indent=2)
