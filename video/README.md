# Submission video and slides

- `VirtualTripod_IJCV.pptx`: 12 slides, 16:9, built by `make_deck.py` from the paper figures.
- `VirtualTripod_IJCV.mp4`: 6.0 min, 1920x1080, English narration (`en-US-AndrewNeural`), built by `make_video.py`.
- `narration.txt`: script, one block per slide (separated by `===`). Every number is taken from the manuscript tables.

Rebuild:

```
python make_deck.py
# export slides to slides/sNN.png (PowerPoint: File > Export > PNG, 1920x1080)
python make_video.py
```
