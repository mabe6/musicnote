"""Build dist/BABFT Note Studio.exe: one file that needs no Python, ffmpeg or other folder.

Usage: py build_exe.py    (needs: py -m pip install pyinstaller numpy pynbs sounddevice, and ffmpeg)

Only the code and the sounds go in; songs, autosave, recent.json, .ai and the listening files stay out. The sounds are
turned into 16-bit 44.1 kHz WAV, which the studio reads without ffmpeg.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import song     # puts midi2nbs and musicnote on the path
import preview

HERE = song.HERE
NAME = "BABFT Note Studio"


def main():
    names = {n.lower() for n in song.timing.NOTE_NAMES}
    folders = {song.NOTE: preview.HERE / "sounds", **{f.name: f for f in (HERE / "sounds").iterdir() if f.is_dir()}}
    if not any(f.stem.lower() in names for f in folders[song.NOTE].glob("*")):  # they are not in the repository
        sys.exit(f"No game recordings in {folders[song.NOTE]}: the exe would only play a plain tone. Put the 25 notes "
                 f"there first (sounds/README.txt).")
    with tempfile.TemporaryDirectory() as tmp:
        for name, folder in folders.items():
            (Path(tmp) / "sounds" / name).mkdir(parents=True)
            for f in folder.iterdir():
                if f.stem.lower() in names:
                    preview.write_wav(Path(tmp) / "sounds" / name / f"{f.stem}.wav",
                                      preview.decode(f).clip(-1, 1))  # an .ogg may go past 1
        subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--windowed",
                        "--name", NAME, "--add-data", f"{tmp}/sounds;sounds", "--paths", str(preview.HERE),
                        "--paths", str(HERE.parent / "musicnote"), "--paths", str(HERE.parent), "--distpath", f"{tmp}/dist",
                        "--workpath", f"{tmp}/build", "--specpath", tmp, str(HERE / "studio.py")], check=True)
        exe = HERE / "dist" / f"{NAME}.exe"
        exe.parent.mkdir(exist_ok=True)
        try:
            shutil.copy(f"{tmp}/dist/{NAME}.exe", exe)
        except PermissionError:  # that one is running: leave it alone
            exe = exe.with_name(f"{NAME} (new).exe")
            shutil.copy(f"{tmp}/dist/{NAME}.exe", exe)
    print(f"{exe}: {exe.stat().st_size / 1e6:.0f} MB, {len(folders)} instruments")


if __name__ == "__main__":
    main()
