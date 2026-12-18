"""Сборка готового приложения (папка dist/FaceAI с FaceAI.exe) — для тех, кому не хочется ставить Python.
  pip install pyinstaller && python build_exe.py
Модели в сборку НЕ входят: приложение скачает их само при первом запуске (поэтому сборка небольшая)."""
import PyInstaller.__main__

PyInstaller.__main__.run([
    "app_gui.py", "--name", "FaceAI", "--noconsole", "--onedir", "--clean", "--noconfirm",
    "--collect-submodules", "faceai",
    "--collect-all", "onnxruntime", "--collect-all", "customtkinter", "--collect-all", "tkinterdnd2",
    "--exclude-module", "torch", "--exclude-module", "torchvision", "--exclude-module", "ultralytics",
    "--exclude-module", "matplotlib", "--exclude-module", "mediapipe", "--exclude-module", "scipy", "--exclude-module", "sklearn",
    "--exclude-module", "pytest", "--exclude-module", "IPython",
])
