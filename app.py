import os
import uuid
import asyncio
import edge_tts
import torch
import soundfile as sf
from flask import Flask, render_template, request, jsonify
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer, pipeline

app = Flask(__name__)

# --- SETUP ---
AUDIO_DIR = "static/audio"
os.makedirs(AUDIO_DIR, exist_ok=True)
device = "cuda:0" if torch.cuda.is_available() else "cpu"

print(f"--- SYSTEM STARTUP ({device.upper()}) ---")

# 1. LOAD EMOTION DETECTOR (GoEmotions - 28 Categories)
print("1. Loading Emotion Engine...")
emotion_classifier = pipeline(
    "text-classification", 
    model="SamLowe/roberta-base-go_emotions", 
    return_all_scores=True
)

# 2. LOAD GENERATIVE MODEL (Parler-TTS)
# We load this once at startup so we don't wait later.
print("2. Loading Generative Voice Engine (Parler-TTS)...")
try:
    generative_model = ParlerTTSForConditionalGeneration.from_pretrained("parler-tts/parler-tts-mini-v1").to(device)
    generative_tokenizer = AutoTokenizer.from_pretrained("parler-tts/parler-tts-mini-v1")
    print("   > Generative Engine Loaded Successfully.")
except Exception as e:
    print(f"   > WARNING: Generative Engine failed to load. {e}")
    generative_model = None

# --- LOGIC: STANDARD ENGINE (Edge-TTS) ---
def get_standard_settings(emotion, intensity):
    """Maps emotion to Rate/Pitch for Standard Engine"""
    rate_str = "+0%"
    pitch_str = "+0Hz"
    
    # Scale intensity
    fast = int(10 + (30 * intensity))
    slow = int(10 + (30 * intensity))
    high = int(5 + (20 * intensity))
    low = int(5 + (15 * intensity))

    # Groups
    happy = ['joy', 'excitement', 'amusement', 'optimism', 'love', 'admiration', 'gratitude', 'pride', 'relief']
    sad = ['sadness', 'grief', 'remorse', 'disappointment', 'embarrassment']
    angry = ['anger', 'annoyance', 'disapproval', 'disgust']
    fear = ['fear', 'nervousness', 'confusion']
    curious = ['curiosity', 'surprise', 'realization']

    if emotion in happy:
        rate_str, pitch_str = f"+{fast}%", f"+{high}Hz"
    elif emotion in sad:
        rate_str, pitch_str = f"-{slow}%", f"-{low}Hz"
    elif emotion in angry:
        rate_str, pitch_str = f"+{fast}%", "-5Hz"
    elif emotion in fear:
        rate_str, pitch_str = f"+{int(fast/1.5)}%", f"+{high}Hz"
    elif emotion in curious:
        rate_str, pitch_str = "-10%", f"+{int(high/2)}Hz"

    return rate_str, pitch_str

async def run_standard_tts(text, emotion, intensity, filename):
    VOICE = "en-US-GuyNeural"
    rate, pitch = get_standard_settings(emotion, intensity)
    communicate = edge_tts.Communicate(text, VOICE, rate=rate, pitch=pitch)
    await communicate.save(os.path.join(AUDIO_DIR, filename))
    return {"mode": "Standard", "rate": rate, "pitch": pitch}

# --- LOGIC: GENERATIVE ENGINE (Parler-TTS) ---
def get_generative_prompt(emotion, intensity):
    """Creates a natural language prompt for the AI"""
    base = "A female speaker with a high-quality voice, "
    adverb = "slightly" if intensity < 0.6 else "very"
    
    happy = ['joy', 'excitement', 'amusement', 'optimism', 'love']
    sad = ['sadness', 'grief', 'remorse', 'disappointment']
    angry = ['anger', 'annoyance', 'disgust']
    fear = ['fear', 'nervousness']
    
    if emotion in happy:
        desc = f"speaking in a {adverb} cheerful and energetic tone, fast pace."
    elif emotion in sad:
        desc = f"speaking in a {adverb} sad, low-pitched, and trembling voice, very slowly."
    elif emotion in angry:
        desc = f"speaking in a {adverb} angry and aggressive tone, harsh delivery."
    elif emotion in fear:
        desc = f"speaking in a {adverb} terrified and shaky whisper, breathless."
    else:
        desc = "speaking in a clear, neutral, and professional tone."
        
    return base + desc

def run_generative_tts(text, emotion, intensity, filename):
    if generative_model is None:
        raise ValueError("Generative model not loaded.")
        
    description = get_generative_prompt(emotion, intensity)
    
    # AI Generation Steps
    input_ids = generative_tokenizer(description, return_tensors="pt").input_ids.to(device)
    prompt_input_ids = generative_tokenizer(text, return_tensors="pt").input_ids.to(device)
    
    generation = generative_model.generate(input_ids=input_ids, prompt_input_ids=prompt_input_ids)
    audio_arr = generation.cpu().numpy().squeeze()
    
    # Save as WAV (Parler works best with WAV)
    filename = filename.replace(".mp3", ".wav")
    sf.write(os.path.join(AUDIO_DIR, filename), audio_arr, generative_model.config.sampling_rate)
    
    return {"mode": "Generative", "prompt_used": description, "filename": filename}

# --- ROUTES ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/synthesize', methods=['POST'])
def synthesize():
    data = request.json
    text = data.get('text', '')
    mode = data.get('mode', 'standard') # 'standard' or 'generative'

    if not text:
        return jsonify({"error": "No text provided"}), 400

    # 1. Detect Emotion
    results = emotion_classifier(text)[0]
    results.sort(key=lambda x: x['score'], reverse=True)
    top = results[0]
    
    filename = f"{uuid.uuid4()}.mp3"
    
    # 2. Route to correct engine
    try:
        if mode == 'generative':
            # Run Generative (Sync)
            stats = run_generative_tts(text, top['label'], top['score'], filename)
            final_filename = stats['filename'] # Might change to .wav
        else:
            # Run Standard (Async)
            stats = asyncio.run(run_standard_tts(text, top['label'], top['score'], filename))
            stats['emotion'] = top['label']
            stats['intensity'] = round(top['score'], 2)
            final_filename = filename

        return jsonify({
            "audio_url": f"/static/audio/{final_filename}",
            "stats": stats,
            "detected_emotion": top['label'],
            "detected_intensity": top['score']
        })

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # usage_reloader=False is CRITICAL. It prevents the app from loading models twice.
    app.run(debug=True, use_reloader=False)