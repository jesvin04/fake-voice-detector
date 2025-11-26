import librosa
import soundfile as sf
import numpy as np
import os


def time_stretch(y, rate=1.1):
    return librosa.effects.time_stretch(y, rate)


def pitch_shift(y, sr, n_steps=2):
    return librosa.effects.pitch_shift(y, sr, n_steps)