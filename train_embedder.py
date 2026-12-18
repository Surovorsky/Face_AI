"""Эмбеддер лиц с ArcFace-лоссом вместо триплетов на LFW.
  python train_embedder.py --data data/webface_aligned --lfw-dir data/aligned/lfw --pairs pairs.txt

ВАЖНО:
 • --data = папка вида <id>/<img>.jpg УЖЕ выровненных 112x112 лиц (CASIA-WebFace / WebFace / Glint360K и т.п.).
 • НЕ обучай на LFW, если оцениваешься на LFW (в v2 было именно так) — скрипт откажется.
   У WebFace есть небольшие пересечения личностей с LFW — удали их по списку overlap.
 • Если нет миллионов лиц — возьми готовый предобученный ArcFace (insightface w600k_r50.onnx) и положи как
   models/embedder.onnx: на практике это лучше любого эмбеддера, обученного на нескольких тысячах личностей."""
import argparse
from collections import Counter
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision import transforms as T
from faceai.config import MEAN, MODELS_DIR, STD
from faceai.losses import ArcMargin
from faceai.models import FaceEmbedder, save_ckpt
from faceai.train_utils import EMA, amp_tools, get_device, seed_everything, step

class Remapped(Dataset):
    """На уровне модуля (а не внутри __main__), иначе на Windows воркеры DataLoader не смогут его создать."""
    def __init__(self, full, idx):
        self.full, self.idx = full, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x, _ = self.full[self.idx[i]]
        return x, self.full.targets[self.idx[i]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--lfw-dir"); ap.add_argument("--pairs")
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--s", type=float, default=32.0); ap.add_argument("--m", type=float, default=0.5)
    ap.add_argument("--min-images", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(MODELS_DIR / "embedder.pt"))
    a = ap.parse_args()
    if a.pairs and "lfw" in Path(a.data).name.lower():
        raise SystemExit("--data выглядит как LFW, а оценка идёт по LFW: это утечка. Возьми другой датасет.")
    seed_everything(); dev = get_device(); use_amp, scaler = amp_tools(dev)

    tf = T.Compose([T.Resize((112, 112)), T.RandomHorizontalFlip(), T.RandomGrayscale(0.05),
                    T.RandomApply([T.ColorJitter(0.3, 0.3, 0.2, 0.03)], 0.8),
                    T.RandomApply([T.RandomAffine(6, (0.03, 0.03), (0.95, 1.05))], 0.5),
                    T.ToTensor(), T.Normalize(MEAN, STD)])
    full = datasets.ImageFolder(a.data, transform=tf)
    cnt = Counter(full.targets)
    keep_cls = sorted(c for c, n in cnt.items() if n >= a.min_images)
    remap = {c: i for i, c in enumerate(keep_cls)}
    idx = [i for i, t in enumerate(full.targets) if t in remap]
    full.targets = [remap.get(t, -1) for t in full.targets]
    print(f"личностей: {len(keep_cls)}, изображений: {len(idx)}")
    loader = DataLoader(Remapped(full, idx), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                        drop_last=True, pin_memory=dev == "cuda", persistent_workers=a.workers > 0)

    model = FaceEmbedder(a.backbone).to(dev)
    head = ArcMargin(512, len(keep_cls), a.s, a.m).to(dev)
    ema = EMA(model)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=a.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(loader), pct_start=0.1)

    do_lfw = bool(a.lfw_dir and a.pairs)
    if do_lfw:
        from eval_embedder import lfw_eval
        from faceai.runtime import Embedder
    best = -1.0
    for ep in range(1, a.epochs + 1):
        model.train(); run = acc = 0.0
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=torch.float16, enabled=use_amp):
                emb = model(x)
            loss, logits = head(emb, y)
            step(loss, opt, scaler, model); sched.step(); ema.update(model)
            run += float(loss); acc += float((logits.argmax(1) == y).float().mean())
        msg = f"ep {ep:02d} loss {run / len(loader):.3f} train-acc {acc / len(loader):.3f}"
        if do_lfw:
            save_ckpt(a.out, ema.m, ema.m.cfg)
            r = lfw_eval(Embedder(a.out), a.lfw_dir, a.pairs)
            msg += f" | LFW acc {r['acc_mean']:.4f} AUC {r['auc']:.4f} TAR@FAR1e-2 {r['tar@far0.01']:.3f}"
            if r["acc_mean"] > best:
                best = r["acc_mean"]; save_ckpt(str(Path(a.out).with_name("embedder_best.pt")), ema.m, ema.m.cfg)
        print(msg)
    save_ckpt(a.out, ema.m, ema.m.cfg)
