from live_audio_capture import LiveAudioCapture, AudioVisualizer
import model
import soundfile as sf
from tts_stt_tools import process_speech_to_text
from ollama import chat
import numpy as np

# NOTE: Make sure to download alll the libraries included above. You may change out your Speech To Text model and ollama LLM anytime as well.
# NOTE: To get the hey_jarvis wake up word model, head to https://github.com/dscripka/openWakeWord/releases/ and download v0.2.0, then move the model.py model to your directory where this main script is in.

wakeupword = model.Model()

capture = LiveAudioCapture(
    sampling_rate=16000,
    chunk_duration=0.1,
    enable_noise_canceling=True,
    aggressiveness=3,
    enable_beep=False,
    use_torch=False,
    device="cuda",
    calibration_duration=1.0,
    use_adaptive_threshold=True
)

def VAD_Function():
    capture.listen_and_record_with_vad(
        output_file="output.wav",
        silence_duration=2.0,
        format="wav",
    )

    #capture.stop()
    audio, sample_rate = sf.read("output.wav")
    return audio

def stt_tool():
    mp3_path = "output.wav"
    output_directory = ""
    model_path = "vosk-model-small-en-us-0.15"
    result = process_speech_to_text(mp3_path, output_directory, model_path)
    print("TRANSCRIPTION:", result)
    return result

def stream_and_visualizer():
    for audio_chunk in capture.stream_audio():
        audio_chunk = (np.clip(audio_chunk, -1.0, 1.0) * 32767).astype(np.int16)
        # ^ Run this if problems occur and Open Wakeup Word (OWW) testing is needed
        predictions = wakeupword.predict(audio_chunk) 
        if predictions["hey_jarvis"] >= 0.5:
            audio = VAD_Function()
            wakeupword.predict(audio)
            result = stt_tool()

            stream = chat(
                model="qwen2.5-coder:7b",
                think=False,
                messages = [
                    {"role": "system", "content": "You are the AI assistant from Iron Man, Jarvis. Your job is to respond back to the user and imitate yourself as Jarvis."},
                    {
                        "role": "user",
                        "content": result,
                    },
                ],
                stream=True,
            )
            for chunk in stream:
                print(chunk.message.content, end="", flush=True)

stream_and_visualizer()
