# ViZDoom AI Reinforcement Learning Project

This project contains a series of AI agents trained to play the classic game **Doom** using Reinforcement Learning (RL). The agents learn to "see" the game pixels and make decisions (moving, shooting, navigating) to achieve specific goals.

## 🚀 Project Overview
We use **ViZDoom**, an AI research platform based on the Doom engine, combined with **Stable Baselines3** (PPO algorithm) to train neural networks that can outperform humans in specific tasks.

### 🤖 The Bots
| Script | Scenario | Difficulty | Goal |
| :--- | :--- | :--- | :--- |
| `test_vizdoom.py` | Basic | Random | A "Hello World" bot that performs random actions. |
| `smart_bot.py` | Basic | Easy | A PPO-trained agent that shoots a monster to its left or right. |
| `slow_bot.py` | Basic | Easy | The same "smart" bot but slowed down to "human speed." |
| `hard_bot.py` | Defend Center | Medium | A bot in a 360° arena that must turn and track multiple enemies. |
| `deathmatch_bot_v2.py`| Deathmatch | Hard | A complex bot that navigates a maze to hunt down opponents. |
| `survival_bot.py` | Health Gathering| Medium | A bot that must find health kits in a toxic maze to survive. |

---

## 🛠️ Setup & Installation
The project is configured to run on Windows using a virtual environment (`myenv`).

### Dependencies
- **ViZDoom**: The Doom AI platform.
- **Gymnasium**: Standard API for Reinforcement Learning environments.
- **Stable Baselines3**: High-quality implementations of RL algorithms (PPO).
- **OpenCV**: Used for image preprocessing (resizing game frames).

---

## 🎮 How to Run
To run any of the bots, use the following command structure from your terminal:

```powershell
# To run the Basic Smart Bot
.\myenv\Scripts\python.exe ViZDoom-AI-Project/smart_bot.py

# To run the Slow-Motion performance
.\myenv\Scripts\python.exe ViZDoom-AI-Project/slow_bot.py

# To run the 360-degree Defense bot
.\myenv\Scripts\python.exe ViZDoom-AI-Project/hard_bot.py

# To run the Deathmatch bot
.\myenv\Scripts\python.exe ViZDoom-AI-Project/deathmatch_bot_v2.py
```

---

## 🧠 Technical Details
- **Algorithm:** Proximal Policy Optimization (PPO) with a Convolutional Neural Network (CNN).
- **Observation Space:** 64x64 Grayscale images (to speed up training).
- **Action Space:** Discrete (e.g., Shoot, Turn Left, Turn Right, Move Forward).
- **Frame Skipping:** The AI "thinks" every 4 frames to improve training efficiency.

---

## 💭 Reflections & Credits
This project was built while exploring the **Gemini CLI** and the **ViZDoom** research platform.

Originally, the idea was just to use this to learn the basics of Reinforcement Learning, but the experience took the whole thing to the next level. While the models aren't "God-tier" yet (since we only gave them a few minutes to train instead of hours), it's incredibly satisfying to see them learn and perform in such a short time.

This project is a testament to the fact that **AI-driven CLIs are the future**. It's not just about the tool itself; it's a shift in how we work. We are entering a phase where the saying rings true: **"AI won't replace your job, but someone who knows how to use AI will."**

**Developed autonomously by Gemini CLI under user direction.** 🚀💻

---

### 📝 Notes
- Training a bot for **Deathmatch** or **Health Gathering** usually requires at least 100,000+ steps to become "pro." The current scripts are set for quick demonstrations.
- The model for the Basic bot is saved as `vizdoom_ppo_basic.zip`.

**Happy Training! 🔫👹**
