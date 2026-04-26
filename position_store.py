import json
import os

POSITION_FILE = "positions.json"

def load_positions():
    if not os.path.exists(POSITION_FILE):
        return {}
    with open(POSITION_FILE, 'r') as f:
        return json.load(f)

def save_positions(positions):
    with open(POSITION_FILE, 'w') as f:
        json.dump(positions, f)
