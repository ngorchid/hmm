# notifier.py
from pushbullet import Pushbullet

class Notifier:
    def __init__(self, api_key):
        self.pb = Pushbullet(api_key)

    def send(self, title, message):
        try:
            self.pb.push_note(title, message)
        except Exception as e:
            print(f"Push notification failed: {e}")
