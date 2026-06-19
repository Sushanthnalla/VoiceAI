import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import time
from faster_whisper import WhisperModel

# SETTINGS
SAMPLE_RATE = 16000
MAX_DURATION = 30
SILENCE_THRESHOLD = 25
SILENCE_LIMIT = 1.2
MODEL_SIZE = "base"

model = WhisperModel(MODEL_SIZE, compute_type="int8")

def record_until_silence():
    print("Speak...")

    recording = []
    silence_start = None
    start_time = time.time()

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16') as stream:
        while True:
            audio_chunk, _ = stream.read(1024)
            recording.append(audio_chunk)

            volume = np.sqrt(np.mean(audio_chunk.astype(np.float32) ** 2))

            if volume < SILENCE_THRESHOLD:
                if silence_start is None:
                    silence_start = time.time()
                elif time.time() - silence_start > SILENCE_LIMIT:
                    print("Silence detected.")
                    break
            else:
                silence_start = None

            if time.time() - start_time > MAX_DURATION:
                print("Max duration reached.")
                break

    audio_data = np.concatenate(recording, axis=0)
    wav.write("input.wav", SAMPLE_RATE, audio_data)


def transcribe():
    segments, info = model.transcribe("input.wav")

    text = ""
    for segment in segments:
        text += segment.text

    return text.strip()


def listen():
    record_until_silence()
    return transcribe()