"""Cross-platform voice alert engine with safe non-Windows fallback."""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import sys
import threading
import time

from drowsiness.config import DISABLE_VOICE

logger = logging.getLogger(__name__)

MESSAGES: dict[int | str, list[str]] = {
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
    ],
}


def _powershell_speak(text: str) -> None:
    """Speak text using Windows System.Speech via PowerShell."""
    clean_text = text.replace("'", " ").replace('"', " ")
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = 1; "
        "$s.Volume = 100; "
        f"$s.Speak('{clean_text}');"
    )
    subprocess.run(
        ["powershell", "-Command", ps_cmd],
        capture_output=True,
        timeout=30,
        check=False,
    )


class VoiceAlert:
    """Asynchronous voice alert manager with cooldowns and graceful fallback."""

    def __init__(self) -> None:
        self.msg_queue: queue.Queue[str] = queue.Queue(maxsize=2)
        self.speaking: bool = False
        self.muted: bool = False
        self.last_spoken: dict[int | str, float] = {}
        self.cooldowns: dict[int | str, int] = {
            1: 15,
            2: 10,
            3: 5,
            "yawn": 15,
            "head": 5,
            "lstm": 15,
            "recovered": 30,
        }
        self.msg_index: dict[int | str, int] = {k: 0 for k in MESSAGES}
        self.last_level: int = 0
        self.recovery_done: bool = False

        self.available: bool = (
            not DISABLE_VOICE
            and sys.platform == "win32"
            and shutil.which("powershell") is not None
        )

        if self.available:
            t = threading.Thread(target=self._worker, daemon=True)
            t.start()
            logger.info("PowerShell speech engine started")
        else:
            logger.warning(
                "Voice alerts unavailable (non-Windows, missing PowerShell, or disabled); "
                "continuing with beeps only."
            )

    def _worker(self) -> None:
        while True:
            try:
                text = self.msg_queue.get(timeout=1)
                if text == "__STOP__":
                    break
                self.speaking = True
                logger.info("Voice alert: %s", text)
                _powershell_speak(text)
                self.speaking = False
                self.msg_queue.task_done()
            except queue.Empty:
                continue
            except Exception as exc:
                logger.warning("Voice alert error: %s", exc)
                self.speaking = False

    def _speak(self, text: str) -> None:
        if self.muted or not self.available:
            return
        if not self.speaking:
            while not self.msg_queue.empty():
                try:
                    self.msg_queue.get_nowait()
                except queue.Empty:
                    break
            try:
                self.msg_queue.put_nowait(text)
            except queue.Full:
                pass

    def _next_msg(self, key: int | str) -> str:
        msgs = MESSAGES[key]
        idx = self.msg_index[key] % len(msgs)
        self.msg_index[key] += 1
        return msgs[idx]

    def _can_speak(self, key: int | str) -> bool:
        elapsed = time.time() - self.last_spoken.get(key, 0)
        can = elapsed >= self.cooldowns.get(key, 15)
        if not can:
            remaining = self.cooldowns.get(key, 15) - elapsed
            logger.debug("Voice cooldown '%s': %.1fs left", key, remaining)
        return can

    def _fire(self, key: int | str) -> None:
        msg = self._next_msg(key)
        self._speak(msg)
        self.last_spoken[key] = time.time()
        logger.debug("Voice fired: %s", key)

    def update(
        self,
        score: int,
        alert_level: int,
        fatigue_label: int,
        yawn_count: int,
        head_nod: bool,
        alert_reason: str,
    ) -> None:
        """Evaluate current state and queue an appropriate voice alert."""
        if alert_level > 0:
            logger.debug(
                "Voice update — score:%s level:%s speaking:%s muted:%s reason:%s",
                score,
                alert_level,
                self.speaking,
                self.muted,
                alert_reason,
            )

        if self.muted or not self.available:
            return

        if self.last_level >= 2 and alert_level == 0:
            if not self.recovery_done and self._can_speak("recovered"):
                self._fire("recovered")
                self.recovery_done = True
                self.last_level = 0
                return
        elif alert_level > 0:
            self.recovery_done = False

        if head_nod and self._can_speak("head"):
            self._fire("head")
            self.last_level = alert_level
            return

        if fatigue_label == 2 and self._can_speak("lstm"):
            self._fire("lstm")
            self.last_level = alert_level
            return

        if yawn_count >= 3 and self._can_speak("yawn"):
            self._fire("yawn")
            self.last_level = alert_level
            return

        if alert_level > 0 and self._can_speak(alert_level):
            self._fire(alert_level)
            self.last_level = alert_level

    def stop(self) -> None:
        """Signal the voice worker thread to stop."""
        if not self.available:
            return
        try:
            self.msg_queue.put_nowait("__STOP__")
        except queue.Full:
            pass
