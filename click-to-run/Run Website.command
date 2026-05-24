#!/bin/zsh

cd "$(dirname "$0")"

clear
echo "Starting Sign Language to English website..."
echo

if [ ! -d ".venv" ]; then
  echo "First run detected. Creating Python environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate

echo "Checking required packages..."
python -m pip install -r requirements.txt

echo
echo "Opening website at http://127.0.0.1:5000"
open "http://127.0.0.1:5000"

echo
echo "Website is running. Keep this window open during your presentation."
echo "Press Control + C in this window to stop it."
echo

python app.py
