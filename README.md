# Music macro v3.1

A Windows macro that builds songs from `.nbs` files in Roblox **Build A Boat For Treasure**: it links the note blocks to your delays, sets every delay time and can paint the delays by time.

**Download:** get the `.exe` from [Releases](https://github.com/mabe6/musicnote/releases).

The old [video tutorial](https://www.youtube.com/watch?v=kC2M0NdMaAI) by [cookieistheb3st](https://www.youtube.com/@cookieistheb3st) shows an earlier version, so the buttons and keys differ.

## Keys

| Key | What it does |
|-----|--------------|
| F5 | Save the point under the mouse |
| F6 | Start the selected job, pause, resume |
| F7 | Stop immediately (or cancel the selected job) |
| F8 | Show / hide the saved points |

## Before you start

- Turn **Shift Lock Switch off** in Roblox settings.
- Point the camera straight down so that all delays and note blocks are visible, then don't move it.
- Don't move or resize the Roblox window after you save the points.

## How to use

1. **Load NBS.** The log shows how many delays you need and which notes the song uses.
2. **Place the delays** in a rectangular grid and chain them left to right, row by row. Connect your start button to delay 1.
3. **Place the note blocks.** A button such as `A15: 0/3` means the song needs 3 blocks of that note.
4. **Save the points:** put the mouse on the spot in the game and press **F5**. First the top left and bottom right delay of the grid, then each note block. The line at the top of the window says what comes next.
5. **Enter Columns and Rows** of your delay grid. Press F8 to check the points; adjust **Skew X / Y** if they are off. If single dots still miss their blocks, tick **Move red dots with the mouse** and drag each one onto its delay block (setting a corner again puts all dots back).
6. **Make Song** (tool 4) → press F6 in Roblox. It starts with the delays that do not simply start the next one (the log lists them; a Normal chain without Repeats has none) and links them for you, then it connects the notes.
7. If a delay still sounds wrong, run **Fix delay** on it. You can type several at once, e.g. `1-100,102,103`. In the log, `delay 4 -> 5-6` means delay 4 starts delays 5 and 6, `delay 5 -> nothing` means delay 5 starts no other delay.
8. **Set Delays** (tool 6) → press F6.
9. Optional: **Paint Delays** (tool 3, hexagon palette open; if you see the colour wheel, click "Less") → press F6.

Hold the right tool yourself, or tick **Press tool key (3 / 4 / 6) at start**.

## Options

- **Chain:** how the delays start each other. You always place and chain them left to right; pick one before **Make Song**. If you change it (or Repeats) on a song that is built already, run **Clear Song** first; **Make Song** then also removes the links of the old choice:
  - **Normal:** one line, no other links. The simplest, good for tutorials. Notes closer than 0.05 s play 0.05 s apart and the next gaps make up for it; the log says how many are late and by how much. Very dense songs get far too slow this way.
  - **0.01 s notes:** every note at its exact time, also notes 0.01 s apart. **Make Song** adds the links this needs. A song without such notes gives the same line as Normal.
- **Repeats:** a tick of its own, works with both chains. A repeated part is built only once, so you need fewer delays. **Make Song** links the repeated parts; the long delays are the pause while such a part plays.
- **Notes only:** always on for now. Game sounds and jets in a song are left out, as building them is not supported yet.
- **Colours...:** change the colour of any delay time.
- **Lowest FPS in game:** the macro's speed follows it. Lower it if clicks get lost.
- **Always on top**, **Save log file**.
- **Advanced options:** waits, **start at delay N**, **Fix delay** (rebuilds the links of one delay or of a list such as `1-100,102,103`, all selected at once; after a pause or a stop start it again from the beginning, it is safe to repeat), **Clear Song** (unbinds all notes, the delays stay), **Show delay table**.

Points and settings are saved automatically in `%APPDATA%\BABFT Music Macro` (the log file is there too).

## If something goes wrong

- The macro stops if Roblox loses focus, the window moves or Shift Lock is on. Fix it, check the log and press F6 again to continue. If you use "Press tool key", put the tool away first.
- **A pause is missing in the song:** Set Delays can rarely miss a click and does not notice it. Check that delay's time in game.
- **Some delays still have 1 s (the game's own value):** the time was not typed in. Raise **Wait at each time field / Unbind step** in Advanced options and run **Set Delays** again: setting the same time twice is harmless.
- **A note is missing or wrong:** type the delay number in **Fix delay** and press F6.
- The game adds about 3 ms to every delay, so long songs play slightly slower.

## Songs

The macro reads `.nbs` files ([Note Block Studio](https://noteblock.studio)). Only notes from F#0 to F#24 are played and tempo changes work. Every built-in instrument is played by the note block.

A custom instrument is a game sound (as BABFT Note Studio saves them). These are left out for now.

With **0.01 s notes**, notes closer together than 0.05 s (the shortest delay) are still played on time: they hang off one earlier delay, so two delays started together, 0.01 s apart in value, play 0.01 s apart.

You can find songs at [Online Sequencer](https://onlinesequencer.net/sequences?sort=2&search=piano): download the MIDI, import it in Note Block Studio and save as `.nbs`.

## Run from source

```powershell
py -m pip install pynbs keyboard
```

```powershell
py musicnote.py
```

Tests: `py -m unittest discover`

## BABFT Note Studio

`babft_note_studio` is a note editor for the game, like Note Block Studio: open a MIDI, hear it with the game's sounds, fix what you want and save an `.nbs` for this macro. Its line at the bottom says when to choose **0.01 s notes**. `BABFT Note Studio.exe` from the release has everything in it. From source (details in its README, in Polish):

```powershell
py -m pip install numpy pynbs sounddevice
```

```powershell
py babft_note_studio/studio.py
```

The game's recordings are not in this repository: without them, notes play a plain tone (or Note Block Studio's harp, if `NBS_DIR` in `midi2nbs/preview.py` is its folder). Anything but a 16-bit WAV needs ffmpeg.

Tests: `py -m unittest discover` in `babft_note_studio` and in `midi2nbs`.

## Help

Ask me on Discord: **mabe5514**
