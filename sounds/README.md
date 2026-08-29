# Alert sounds

Drop your two alert mp3 files in this folder, named exactly:

- `sound1.mp3` — "Sound 1"
- `sound2.mp3` — "Sound 2"

`main2.py` loads them by these exact filenames (see `SOUND_FILES` in
`main2.py`). Which one plays on a given alert is controlled by the
`sound_mode` setting, editable from the dashboard's Settings modal (or via
`POST /api/settings`):

- `sound1` — always play `sound1.mp3`
- `sound2` — always play `sound2.mp3`
- `random` — pick one at random each time an alert starts
- `alternating` — flip between the two on every new alert

If a file is missing, `main2.py` logs a warning and skips playback rather
than crashing.
