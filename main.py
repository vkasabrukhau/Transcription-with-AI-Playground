import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import queue, threading

SAMPLE_RATE = 16000
CHUNK_SECONDS = 3
CHANNELS = 1

model = WhisperModel("base.en", device="cpu", compute_type="int8")
audio_queue = queue.Queue()

def audio_callback(indata, frames, time, status):
    audio_queue.put(indata.copy())

def transcribe_loop():
    buffer = np.array([], dtype=np.float32)
    chunk_size = SAMPLE_RATE * CHUNK_SECONDS

    while True:
        chunk = audio_queue.get()
        buffer = np.append(buffer, chunk.flatten())

        if len(buffer) >= chunk_size:
            audio_to_process = buffer[:chunk_size]
            buffer = buffer[chunk_size:]

            segments, _ = model.transcribe(audio_to_process, language="en")
            for segment in segments:
                print(f"[{segment.start:.1f}s] {segment.text.strip()}")

transcribe_thread = threading.Thread(target=transcribe_loop, daemon=True)
transcribe_thread.start()

print("Listening... (Ctrl+C to stop)")
with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS,
                    dtype="float32", callback=audio_callback):
    threading.Event().wait()