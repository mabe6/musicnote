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

1. **Load NBS.** The log shows how many delays you need and which notes and game items the song uses.
2. **Place the delays** in a rectangular grid and chain them left to right, row by row. Connect your start button to delay 1.
3. **Place the note blocks.** A button such as `A15: 0/3` means the song needs 3 blocks of that note. A song with game sounds (see [Songs](#songs)) also lists items such as `door wooden F#12: 0/1`: place one of that item for each button.
4. **Save the points:** put the mouse on the spot in the game and press **F5**. First the top left and bottom right delay of the grid, then each note block, then each item. The line at the top of the window says what comes next.
5. **Enter Columns and Rows** of your delay grid. Press F8 to check the points; adjust **Skew X / Y** if they are off. If single dots still miss their blocks, tick **Move red dots with the mouse** and drag each one onto its delay block (setting a corner again puts all dots back).
6. **Make Song** (tool 4) → press F6 in Roblox. It starts with the delays that do not simply start the next one (the log lists them: repeats and notes under 0.05 s apart) and links them for you, then it connects the notes.
7. If a delay still sounds wrong, run **Fix delay** on it. You can type several at once, e.g. `1-100,102,103`. In the log, `delay 4 -> 5-6` means delay 4 starts delays 5 and 6, `delay 5 -> nothing` means delay 5 starts no other delay.
8. **Set Delays** (tool 6) → press F6.
9. If the log lists **jets**, switch those delays from Legacy to the normal mode by hand: a jet sounds as long as its delay is on.
10. Optional: **Paint Delays** (tool 3, hexagon palette open; if you see the colour wheel, click "Less") → press F6.

Hold the right tool yourself, or tick **Press tool key (3 / 4 / 6) at start**.

## Options

- **Straight chain:** always plans one line of delays from left to right, with no other links: the fastest to build and the easiest to show in a tutorial. A song with no notes under 0.05 s apart (and Repeats off) is such a line anyway, with the same times. Otherwise notes that are too close play 0.05 s apart and the next gaps make up for it; the log says how many notes are late and by how much. Very dense songs get far too slow this way. Jets are left out. It cannot be on together with Repeats.
- **Repeats:** builds a repeated part of the song only once, so you need fewer delays. It also works for parts with notes 0.01 s apart. Chain all delays left to right as always: **Make Song** links the repeated parts for you. Turn it on before Make Song; the log says how many delays it saves.
- **Notes only (skip game sounds):** plans the song without its game sounds and jets, so you need no items and no delays for them.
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

A custom instrument is a game item named after it, such as `door wooden` or `cannon shot` (as BABFT Note Studio saves game sounds). Game sounds have no pitch, so each key row of an instrument is its own item. A `random jetsound` note is a jet: it gets its own delay, as long as the jet sounds (its length is in the note's fine pitch, 1 s if there is none).

Notes closer together than 0.05 s (the shortest delay) are still played on time: they hang off one earlier delay, so two delays started together, 0.01 s apart in value, play 0.01 s apart.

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
