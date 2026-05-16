import threading
import time
import queue
import subprocess

MESSAGES = {
    1: [
        "Attention. Your drowsiness is building up. Stay focused on the road.",
        "Caution. You seem tired. Consider taking a short break.",
        "Hey. Stay alert. Your fatigue level is rising.",
    ],
    2: [
        "Warning. You are showing signs of fatigue. Please pull over safely.",
        "Your drowsiness is at a concerning level. Please rest soon.",
        "You have been driving too long. Please stop safely and take rest.",
    ],
    3: [
        "Critical alert. You are severely fatigued. Pull over immediately.",
        "Danger. Your drowsiness is critical. Stop driving now.",
        "Emergency. Severe fatigue detected. Stop the vehicle immediately.",
    ],
    "yawn": [
        "You have yawned multiple times. Your body needs rest.",
        "Repeated yawning detected. Please take a short break.",
    ],
    "head": [
        "Head nodding detected. This is a sign of microsleep. Stop immediately.",
        "Your head is drooping. Please pull over now.",
    ],
    "lstm": [
        "A.I. analysis shows severe fatigue. Please take an immediate break.",
        "Long term fatigue pattern detected. Your reaction time is impaired.",
    ],
    "recovered": [
        "Great. Your alertness has improved. Stay focused and drive safely.",
        "Your drowsiness score has dropped. You seem more alert now.",
    ]
}

def _powershell_speak(text):
    """
    Uses Windows built-in speech engine via PowerShell.
    Most reliable method — works every time, no pyttsx3 bugs.
    """
    # Escape any quotes in text
    text = text.replace("'", " ").replace('"', " ")
    ps_cmd = (
        f"Add-Type -AssemblyName System.Speech; "
        f"$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.Rate = 1; "
        f"$s.Volume = 100; "
        f"$s.Speak('{text}');"
    )
    subprocess.run(
        ["powershell", "-Command", ps_cmd],
        capture_output=True,
        timeout=30
    )

class VoiceAlert:
    def __init__(self):
        self.msg_queue     = queue.Queue(maxsize=2)
        self.speaking      = False
        self.muted         = False
        self.last_spoken   = {}
        self.cooldowns     = {
            1          : 15,
            2          : 10,
            3          : 5,
            "yawn"     : 15,
            "head"     : 5,
            "lstm"     : 15,
            "recovered": 30
        }
        self.msg_index     = {k: 0 for k in MESSAGES}
        self.last_level    = 0
        self.recovery_done = False

        # Start worker thread
        t = threading.Thread(target=self._worker, daemon=True)
        t.start()
        print("[VOICE] PowerShell speech engine started!")

    def _worker(self):
        while True:
            try:
                text = self.msg_queue.get(timeout=1)
                if text == "__STOP__":
                    break
                self.speaking = True
                print(f"[VOICE] >>> {text}")
                _powershell_speak(text)
                self.speaking = False
                self.msg_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[VOICE ERROR] {e}")
                self.speaking = False

    def _speak(self, text):
        if self.muted:
            return
        if not self.speaking:
            # Clear queue first then add new message
            while not self.msg_queue.empty():
                try:
                    self.msg_queue.get_nowait()
                except:
                    pass
            try:
                self.msg_queue.put_nowait(text)
            except queue.Full:
                pass

    def _next_msg(self, key):
        msgs = MESSAGES[key]
        idx  = self.msg_index[key] % len(msgs)
        self.msg_index[key] += 1
        return msgs[idx]

    def _can_speak(self, key):
        elapsed = time.time() - self.last_spoken.get(key, 0)
        can     = elapsed >= self.cooldowns.get(key, 15)
        if not can:
            remaining = self.cooldowns.get(key, 15) - elapsed
            print(f"[VOICE] Cooldown '{key}': {remaining:.1f}s left")
        return can

    def _fire(self, key):
        msg = self._next_msg(key)
        self._speak(msg)
        self.last_spoken[key] = time.time()
        print(f"[VOICE] Fired: {key}")

    def update(self, score, alert_level, fatigue_label,
               yawn_count, head_nod, alert_reason):

        if alert_level > 0:
            print(f"[VOICE] update — score:{score} "
                  f"level:{alert_level} "
                  f"speaking:{self.speaking} "
                  f"muted:{self.muted}")

        if self.muted:
            return

        # Recovery
        if self.last_level >= 2 and alert_level == 0:
            if not self.recovery_done and self._can_speak("recovered"):
                self._fire("recovered")
                self.recovery_done = True
                self.last_level    = 0
                return
        else:
            if alert_level > 0:
                self.recovery_done = False

        # Head nod — highest priority
        if head_nod and self._can_speak("head"):
            self._fire("head")
            self.last_level = alert_level
            return

        # LSTM severe fatigue
        if fatigue_label == 2 and self._can_speak("lstm"):
            self._fire("lstm")
            self.last_level = alert_level
            return

        # Too many yawns
        if yawn_count >= 3 and self._can_speak("yawn"):
            self._fire("yawn")
            self.last_level = alert_level
            return

        # Level alerts
        if alert_level > 0 and self._can_speak(alert_level):
            self._fire(alert_level)
            self.last_level = alert_level

    def stop(self):
        try:
            self.msg_queue.put_nowait("__STOP__")
        except:
            pass