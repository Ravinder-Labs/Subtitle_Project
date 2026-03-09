import os
import whisper
import warnings
from prefect import task, flow

# Ignore messy warnings
warnings.filterwarnings("ignore")

# --- WORKER 1: THE RIPPER ---
@task
def extract_audio():
    print("🎬 Step 1: Ripping audio from video...")
    
    # Check if video exists first
    if not os.path.exists("input_video.mp4"):
        raise FileNotFoundError("❌ Error: 'input_video.mp4' is missing!")

    # Force overwrite (-y) and hide noise (-loglevel error)
    exit_code = os.system("ffmpeg -i input_video.mp4 -vn -acodec pcm_s16le -ar 44100 -ac 2 raw_audio.wav -y -loglevel error")
    
    if exit_code != 0:
        raise RuntimeError("❌ Error: FFmpeg failed to extract audio.")
        
    return "raw_audio.wav"

# --- WORKER 2: THE MAGIC FILTER (FIXED) ---
@task
def clean_audio(audio_file):
    print("🧹 Step 2: Cleaning noise (This takes time)...")
    
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"❌ Error: {audio_file} was not created in Step 1.")

    # FIX: We use 'python3 -m demucs.separate' so the system finds it 100% of the time
    cmd = f"python3 -m demucs.separate -n htdemucs --two-stems=vocals {audio_file}"
    print(f"   Executing: {cmd}")
    exit_code = os.system(cmd)
    
    # Locate the file (Demucs creates this specific path)
    clean_path = "separated/htdemucs/raw_audio/vocals.wav"
    
    if os.path.exists(clean_path):
        print(f"✅ Clean voice file found at: {clean_path}")
        return clean_path
    else:
        # If failed, we print the error clearly
        raise FileNotFoundError("❌ Error: Demucs finished but did not create the output file. Check terminal for errors.")

# --- WORKER 3: THE SMART STUDENT ---
@task
def transcribe(clean_audio_path):
    print("🧠 Step 3: Listening and writing text (Whisper)...")
    
    model = whisper.load_model("medium")
    print("📝 Transcribing now... (This might take 1-2 minutes)")
    
    result = model.transcribe(clean_audio_path, fp16=False)
    
    output_file = "final_subtitles.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(result["text"])
    
    print(f"🎉 DONE! Your subtitles are saved in: {output_file}")

# --- THE MANAGER ---
@flow
def run_factory():
    raw_sound = extract_audio()
    clean_voice = clean_audio(raw_sound)
    transcribe(clean_voice)

if __name__ == "__main__":
    if os.path.exists("input_video.mp4"):
        run_factory()
    else:
        print("❌ STOP: Please put 'input_video.mp4' in this folder first!")
