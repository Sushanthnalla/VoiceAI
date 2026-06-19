import subprocess
import tempfile
import os
import winsound

VOICE_MODEL = "en_US-lessac-high.onnx"
PIPER_PATH = "piper/piper.exe"

def speak(text):
    if not text.strip():
        return

    # Remove emojis
    text = text.encode("utf-8", "ignore").decode("utf-8")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        output_path = f.name

    command = [
        PIPER_PATH,
        "--model", VOICE_MODEL,
        "--output_file", output_path
    ]

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        text=True,
        encoding="utf-8"
    )

    process.communicate(text)

    winsound.PlaySound(output_path, winsound.SND_FILENAME)

    try:
        os.remove(output_path)
    except:
        pass