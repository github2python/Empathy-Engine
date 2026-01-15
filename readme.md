# The Empathy Engine 🎙️

**"Giving AI a Human Voice"**

The **Empathy Engine** is an advanced Text-to-Speech (TTS) application that bridges the gap between robotic AI voices and human expression. Unlike standard TTS systems that read text monotonically, this engine **detects the underlying emotion** of your text (e.g., Joy, Fear, Remorse, Curiosity) and dynamically modulates the voice to match that feeling.

It features a **Hybrid Architecture** that gives users the best of both worlds:

1.  **Standard Mode (Edge-TTS):** Instant, reliable, and uses mathematical heuristics to adjust pitch and speed.
2.  **Generative Mode (Parler-TTS):** State-of-the-Art (SOTA) AI that generates audio from scratch based on natural language style prompts (e.g., _"speaking in a trembling, terrified whisper"_).

---

## 🚀 Key Features

- **Granular Emotion Detection:** Uses the `roberta-base-go_emotions` model to detect **28 distinct emotions** (not just "Happy" or "Sad", but nuanced states like "Relief," "Amusement," "Nervousness," and "Curiosity").
- **Intensity Scaling:** The voice doesn't just change; it scales. A "slightly sad" sentence sounds different from a "devastated" one.
- **Hybrid Voice Engine:**
  - **Standard:** Uses Microsoft Neural voices (via `edge-tts`) for real-time, high-quality synthesis.
  - **Generative:** Uses `Parler-TTS` (Mini v1) to "act out" the text like a human voice actor.
- **Modern Web Interface:** A sleek, dark-themed UI built with Flask to visualize emotion stats and control the engine.

---

## ⚠️ Important Prerequisites (Read First)

This is a heavy AI application. Please ensure your system meets these requirements before installing:

- **Disk Space:** You need at least **3 GB** of free space. (The AI models alone are ~1.5 GB).
- **Time:** The first time you run the app, it will download large models. **This can take 5-15 minutes** depending on your internet speed.
- **System:** Works on Windows 10/11, macOS, and Linux.
- **Hardware:** A dedicated GPU (NVIDIA) is recommended for "Generative Mode." On a standard CPU, Generative Mode will take **15-30 seconds** to generate one sentence.

---

## 🛠️ Installation Guide

Follow these steps exactly to set up the project on Windows.

### 1. Install Git and Python

Ensure you have **Python 3.10+** and **Git** installed on your machine.

- [Download Python](https://www.python.org/downloads/)
- [Download Git](https://git-scm.com/downloads)

### 2. Clone the Repository

Open your terminal (Command Prompt or PowerShell) and run:

```bash
git clone https://github.com/github2python/Empathy-Engine

cd EmpathyEngine
```

### 3. Create a Virtual Environment

This keeps your project libraries separate from your system.

```bash
python -m venv venv
.\venv\Scripts\activate

```

_(You should see `(venv)` appear at the start of your command line)._

### 4. Install Dependencies

This step will download the necessary libraries. Note the special command for the Generative AI library.

```bash
# Install standard libraries
pip install flask edge-tts transformers torch scipy soundfile

# Install the Generative AI library directly from GitHub
pip install git+https://github.com/huggingface/parler-tts.git

```

---

## ▶️ How to Run

1. **Start the Application:**
   Make sure your virtual environment is active `(venv)` and run:

```bash
python app.py

```

2. **Wait for Startup:**
   You will see `--- SYSTEM STARTUP ---`.

- It will download the **Emotion Model** (approx 500MB).
- It will download the **Generative Voice Model** (approx 900MB).
- _Do not close the window until you see `Running on http://127.0.0.1:5000`._

3. **Open in Browser:**
   Go to [http://127.0.0.1:5000](http://127.0.0.1:5000) in Chrome or Edge.

---

## 🧠 Design Choices & Logic

The core challenge of this project was: _"How do we map a detected emotion (data) to a human voice (audio)?"_ We solved this using two different logical approaches.

### 1. The Emotion Engine (The "Brain")

I chose the **GoEmotions** dataset (via the `SamLowe/roberta-base-go_emotions` model) because simple Sentiment Analysis (Positive/Negative) is too crude for voice acting.

- **Why?** "Positive" could mean "Calm" (slow voice) or "Excited" (fast voice). We needed to know _which one_.
- **Result:** We categorize 28 emotions into 5 vocal groups: _High Energy (Joy), Low Energy (Sadness), Aggressive (Anger), Anxious (Fear), and Inquisitive (Curiosity)._

### 2. Standard Mode Logic

This mode prioritizes **Speed** and **Reliability**.

- **Logic:** We use linear scaling math to map the Emotion Intensity Score (0% - 100%) to Pitch and Rate parameters.
- **Example:**
- _Input:_ "I am so sad." (Detected: Sadness, Intensity: 0.8)
- _Mapping:_ `Rate = Base_Rate - (30 * 0.8)` and `Pitch = Base_Pitch - (15 * 0.8)`.
- _Result:_ The voice slows down by -24% and drops pitch by -12Hz.

### 3. Generative Mode Logic (Semantic Prompting)

This mode prioritizes **Realism** and **Nuance**.

- **Logic:** Instead of math, we use **Prompt Engineering**. We dynamically construct a natural language description for the AI based on the detected emotion.
- **Example:**
- _Input:_ "I am terrified!" (Detected: Fear, Intensity: 0.9)
- _Prompt Generated:_ "A female speaker with a high-quality voice, speaking in a **very terrified and shaky whisper**, with a **breathless quality**."
- _Result:_ The AI understands the words "shaky" and "breathless" and generates audio artifacts (like trembling breaths) that mathematical code cannot create.

---

## ❓ Troubleshooting

**Q: The Generative Voice takes forever.**

- **A:** This is normal if you do not have an NVIDIA GPU. On a CPU, it has to calculate billions of parameters. Use **Standard Mode** for fast testing and save Generative Mode for the final demo.

**Q: "Flash Attention 2 is not installed"**

- **A:** You can ignore this warning. It is an optimization for high-end servers. The app works fine without it.

---
