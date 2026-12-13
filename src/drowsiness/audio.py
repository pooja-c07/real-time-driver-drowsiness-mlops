"""Safe audio beep initialization and playback with device fallback."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pygame

logger = logging.getLogger(__name__)


def _make_beep(frequency: int = 1000, duration: float = 0.5, volume: float = 0.9) -> Any:
    sample_rate = 44100
    samples = int(sample_rate * duration)
    t = np.linspace(0, duration, samples, False)
    wave = (np.sin(2 * np.pi * frequency * t) * volume * 32767).astype(np.int16)
    wave = np.column_stack([wave, wave])
    return pygame.sndarray.make_sound(wave)


class BeepPlayer:
    """Wrapper around pygame.mixer that degrades gracefully if audio is unavailable."""

    def __init__(self) -> None:
        self.enabled: bool = False
        self.sounds: dict[int, Any] = {}
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
            self.sounds = {
                1: _make_beep(600, 0.3),
                2: _make_beep(900, 0.5),
                3: _make_beep(1200, 0.8),
            }
            self.enabled = True
        except Exception as exc:
            logger.warning("Audio device unavailable (%s); continuing without beeps.", exc)

    def play(self, level: int) -> None:
        """Play beep for alert level 1-3 if audio is available."""
        if not self.enabled:
            return
        sound = self.sounds.get(min(max(level, 1), 3))
        if sound is not None:
            try:
                sound.play()
            except Exception as exc:
                logger.warning("Failed to play beep: %s", exc)

    def quit(self) -> None:
        """Shut down pygame mixer if initialized."""
        if self.enabled:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
            self.enabled = False
