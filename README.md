# Sign Language to English

A local Flask website that uses Python, OpenCV, and MediaPipe to read hand landmarks from your webcam and translate supported static signs into English text.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Supported signs

This prototype recognizes ASL-style static signs for `A`, `B`, `C`, `I`, `L`, `O`, `V`, `W`, `Y`, plus `SPACE` and `DELETE`.

For better accuracy, use a bright room, keep one hand in the camera frame, and hold each sign steady for about one second.
