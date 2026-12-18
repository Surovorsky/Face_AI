"""Запуск FaceAI: при первом запуске создаёт окружение .venv и ставит компоненты, затем открывает приложение.
Использует только стандартную библиотеку, поэтому работает на «голом» Python. Вызывается из FaceAI.bat."""
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
WIN = os.name == "nt"


def venv_python(windowless=False):
    if WIN:
        return VENV / "Scripts" / ("pythonw.exe" if windowless else "python.exe")
    return VENV / "bin" / "python"


def say(title, text, error=False):
    print(f"\n[{title}] {text}\n")
    try:                                    # то же окошком — чтобы увидели, даже если консоль закроется
        import tkinter
        from tkinter import messagebox
        root = tkinter.Tk(); root.withdraw()
        (messagebox.showerror if error else messagebox.showinfo)(title, text)
        root.destroy()
    except Exception:
        pass


def run(cmd):
    return subprocess.run([str(c) for c in cmd], cwd=HERE).returncode


def main():
    if sys.version_info < (3, 9):
        say("FaceAI", f"Нужен Python 3.9 или новее, а установлен {sys.version.split()[0]}.\n"
                      "Скачайте свежий Python с https://www.python.org/downloads/", True)
        return 1
    py = venv_python()
    if not py.exists():
        print("Первый запуск: устанавливаю компоненты (1-3 минуты, нужен интернет)...")
        try:
            venv.EnvBuilder(with_pip=True, clear=True).create(VENV)
        except Exception as e:
            say("FaceAI", f"Не удалось создать окружение: {e}", True)
            return 1
        run([py, "-m", "pip", "install", "--quiet", "--upgrade", "pip"])
        if run([py, "-m", "pip", "install", "-r", HERE / "requirements-app.txt"]) != 0:
            shutil.rmtree(VENV, ignore_errors=True)      # чтобы следующий запуск попробовал заново
            say("FaceAI", "Не удалось установить компоненты. Проверьте интернет и запустите снова.\n"
                          "Если Python очень новый (например 3.14), поставьте Python 3.12 с python.org.", True)
            return 1
    if run([py, "-c", "import faceai.gui"]) != 0:
        say("FaceAI", "Не получается загрузить приложение (возможно, в вашем Python нет tkinter).\n"
                      "Переустановите Python с python.org и оставьте галочку «tcl/tk and IDLE».", True)
        return 1
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) if WIN else 0
    subprocess.Popen([str(venv_python(windowless=True)), str(HERE / "app_gui.py")], cwd=HERE, creationflags=flags)
    return 0


if __name__ == "__main__":
    sys.exit(main())
