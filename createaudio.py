import numpy as np
from scipy.io.wavfile import write

filename="alert.wav"
duration=1.0
frequency=1000
sample_rate=44100
"""
    Generates a beep sound and saves it as a WAV file.

    :param filename: Name of the output WAV file
    :param duration: Duration of the sound in seconds
    :param frequency: Frequency of the beep in Hz
    :param sample_rate: Sampling rate in Hz
"""
t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
# Generate a sine wave at the desired frequency
waveform = 0.5 * np.sin(2 * np.pi * frequency * t)

    # Convert to 16-bit PCM format
waveform_integers = np.int16(waveform * 32767)

    # Save as WAV file
write(filename, sample_rate, waveform_integers)
print(f"Alert sound saved as {filename}")

