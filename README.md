# Word Hunt autoplayer

Plays GamePigeon **Word Hunt** on your iPhone from your Mac, using iPhone Mirroring. It reads the board from the screen, finds the words, and swipes them for you, best points per second first.

## Requirements

- A Mac and iPhone that support iPhone Mirroring (macOS Sequoia 15 or later)
- Python 3 with Tkinter (with Homebrew Python, also run `brew install python-tk`)

## Install

```bash
git clone <your-repo-url> wordhunt
cd wordhunt
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Permissions

On first run, macOS asks you to let your terminal app record the screen, control the computer and monitor input. Allow these in **System Settings > Privacy & Security**, then quit and reopen the terminal.

## Usage

```bash
python3 wordhunt.py
```

1. Open iPhone Mirroring and start a Word Hunt game.
2. Drag a box around the iPhone Mirroring window.
3. Choose the board size (4×4 or 5×5).
4. Press **Right Option (⌥)** to start.

| Key | Action |
| --- | --- |
| Right Option (⌥) | Start / pause / resume |
| Esc | Stop |

### Fixing misread letters

Uncertain letters are highlighted yellow. Type the correct letter into the grid and press Right Option. The program remembers your correction in `learned_letters.npz`.

### If letters get skipped

Raise the **ms per mouse step** slider.

## Settings

The top of `wordhunt.py` holds the key codes, round length (`ROUND_SECONDS`) and swipe timing.

## Word list

`words.txt` is the list of accepted words, one per line. You can replace it with your own. If it is missing, the program downloads the [ENABLE list](https://github.com/dolph/dictionary).

## Disclaimer

For personal and educational use. Automating a game may break its rules or the platform's terms, and playing against people with it is unfair to them. Use it at your own risk. Not affiliated with GamePigeon or Apple.
