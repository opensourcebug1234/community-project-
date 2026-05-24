# Local Hosting Version

This folder contains only the files needed to run the Sign Language to English website locally.

## Start the website

```bash
cd local-hosting
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser and allow camera access.

## Files

- `app.py` runs the Flask server, OpenCV webcam stream, and gesture translation.
- `index.html` is the presentation-ready website.
- `requirements.txt` lists the Python packages.
