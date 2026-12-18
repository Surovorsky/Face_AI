"""FaceAI v3 — камера: детекция+трекинг -> выравнивание -> личность/возраст/пол/эмоции/фенотип.
  python app.py                                   # всё, что найдёт в models/
  python app.py --embedder models/w600k_r50.onnx  # предобученный ArcFace
  python app.py --legacy-age models/pt/age_gen_eth.pt   # старые веса v2 (исправленная загрузка)
Клавиши: q/Esc — выход, n — переименовать самое большое лицо, x — удалить его из базы (право на удаление).
Хранятся только эмбеддинги (не фото). Включи --encrypt, чтобы шифровать их ключом из data/db.key."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
from faceai.config import DATA_DIR, MODELS_DIR
from faceai.db import FaceDB
from faceai.detector import FaceDetector
from faceai.hud import draw_panels, person_lines
from faceai.mesh import MeshLandmarker
from faceai.pipeline import Analyzer, TrackState
from faceai.runtime import AgeGender, Attributes, Embedder, Emotion


def optional(label, fn):
    try:
        m = fn(); print(f"[ok]   {label}"); return m
    except Exception as e:
        print(f"[skip] {label}: {e}"); return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0); ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--detector", default=str(MODELS_DIR / "yolo_face.pt")); ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--embedder", default=str(MODELS_DIR / "embedder"))
    ap.add_argument("--age-gender", default=str(MODELS_DIR / "age_gender"))
    ap.add_argument("--legacy-age", default=None, help="путь к старому age_gen_eth.pt из v2")
    ap.add_argument("--emotion", default=str(MODELS_DIR / "emotion"))
    ap.add_argument("--attributes", default=str(MODELS_DIR / "attributes"))
    ap.add_argument("--no-pheno", action="store_true")
    ap.add_argument("--show-ethnicity", action="store_true", help="выключено по умолчанию (см. README: этика/GDPR)")
    ap.add_argument("--db", default=str(DATA_DIR / "faces.db")); ap.add_argument("--encrypt", action="store_true")
    ap.add_argument("--t-match", type=float, default=0.45); ap.add_argument("--t-new", type=float, default=0.30)
    ap.add_argument("--interval", type=float, default=0.25, help="как часто анализировать каждый трек, сек")
    a = ap.parse_args()

    detector = FaceDetector(a.detector, conf=a.conf)
    mesh = MeshLandmarker()
    db = FaceDB(a.db, a.t_match, a.t_new, key_path=str(DATA_DIR / "db.key") if a.encrypt else None)
    embedder = optional("эмбеддер", lambda: Embedder(a.embedder))
    ag = (optional("возраст/пол (legacy v2)", lambda: AgeGender(a.legacy_age, legacy=True)) if a.legacy_age
          else optional("возраст/пол", lambda: AgeGender(a.age_gender)))
    emo = optional("эмоции", lambda: Emotion(a.emotion))
    attrs = optional("признаки (волосы/борода/очки…)", lambda: Attributes(a.attributes))
    analyzer = Analyzer(mesh, db, embedder, ag, emo, attrs, pheno=not a.no_pheno)
    attr_thr = (attrs.m.cfg.get("thresholds") if attrs else None)

    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    pool, states, t_prev, fps = ThreadPoolExecutor(2), {}, time.time(), 0.0

    def job(st, frame, box):
        try:
            analyzer.analyze(st, frame, box)
        except Exception as e:
            print(f"[analyze] трек {st.tid}: {type(e).__name__}: {e}")
        finally:
            st.busy = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.mirror:
            frame = cv2.flip(frame, 1)
        now = time.time()
        for tid, box, _ in detector.track(frame):
            st = states.setdefault(tid, TrackState(tid)); st.box, st.last_seen = box, now
            if not st.busy and now - st.last_analysis >= a.interval:
                st.busy, st.last_analysis = True, now
                pool.submit(job, st, frame.copy(), box)
        for tid in [t for t, s in states.items() if now - s.last_seen > 3.0]:
            del states[tid]
        panels = []
        for st in states.values():
            if now - st.last_seen < 0.5 and st.box:
                with st.lock:
                    lines = person_lines(st, Analyzer.summary(st), a.show_ethnicity,
                                         attrs.names if attrs else None, attr_thr)
                panels.append((st.box, lines))
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3); t_prev = now
        out = draw_panels(frame, panels, f"{fps:.0f} FPS | людей в базе: {len(db)} | q — выход, n — имя, x — удалить")
        cv2.imshow("FaceAI v3", out)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        big = max((s for s in states.values() if s.pid), key=lambda s: (s.box[2] - s.box[0]) * (s.box[3] - s.box[1]),
                  default=None)
        if k == ord("n") and big:
            name = input(f"имя для {big.pid}: ").strip()
            if name:
                db.rename(big.pid, name); big.name = name
        if k == ord("x") and big and input(f"удалить {big.name} ({big.pid}) из базы? [y/N] ").lower() == "y":
            db.delete_person(big.pid)
            for s in states.values():
                if s.pid == big.pid:
                    s.status = s.pid = s.name = None; s.embs = []
    cap.release(); cv2.destroyAllWindows(); pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
