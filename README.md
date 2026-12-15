# Music macro v3.0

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
6. **Make Song** (tool 4) → press F6 in Roblox.
7. **Set Delays** (tool 6) → press F6.
8. Optional: **Paint Delays** (tool 3, hexagon palette open; if you see the colour wheel, click "Less") → press F6.

Hold the right tool yourself, or tick **Press tool key (3 / 4 / 6) at start**.

## Options

- **Repeats:** builds a repeated part of the song only once, so you need fewer delays. The chain is then not one straight line: the log lists the delays to connect by hand or with **Fix delay**.
- **Colours...:** change the colour of any delay time.
- **Lowest FPS in game:** the macro's speed follows it. Lower it if clicks get lost.
- **Always on top**, **Save log file**.
- **Advanced options:** waits, **start at delay N**, **Fix delay** (rebuilds one delay's links), **Clear Song** (unbinds all notes, the delays stay), **Show delay table**.

Points and settings are saved automatically in `%APPDATA%\BABFT Music Macro` (the log file is there too).

## If something goes wrong

- The macro stops if Roblox loses focus, the window moves or Shift Lock is on. Fix it, check the log and press F6 again to continue. If you use "Press tool key", put the tool away first.
- **A pause is missing in the song:** Set Delays can rarely miss a click and does not notice it. Check that delay's time in game.
- **A note is missing or wrong:** type the delay number in **Fix delay** and press F6.
- The game adds about 3 ms to every delay, so long songs play slightly slower.

## Songs

The macro reads `.nbs` files ([Note Block Studio](https://noteblock.studio)). Only notes from F#0 to F#24 are played; instruments are ignored and tempo changes work.

You can find songs at [Online Sequencer](https://onlinesequencer.net/sequences?sort=2&search=piano): download the MIDI, import it in Note Block Studio and save as `.nbs`.

## Run from source

```powershell
py -m pip install pynbs keyboard
```

```powershell
py musicnote.py
```

Tests: `py -m unittest discover`

## Help

Ask me on Discord: **mabe5514**
