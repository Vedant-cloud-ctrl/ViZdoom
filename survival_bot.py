import os
import time
import numpy as np
import cv2
import gymnasium as gym
from gymnasium import spaces
import vizdoom as vzd
from stable_baselines3 import PPO

class VizDoomHealth(gym.Env):
    def __init__(self, render=False):
        super(VizDoomHealth, self).__init__()
        self.game = vzd.DoomGame()
        scenarios_path = os.path.join(os.path.dirname(vzd.__file__), "scenarios")
        self.game.load_config(os.path.join(scenarios_path, "health_gathering_supreme.cfg"))
        self.game.set_window_visible(render)
        self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
        self.game.init()
        
        # Actions: [Forward, Turn Left, Turn Right]
        self.action_space = spaces.Discrete(3)
        self.actions = [
            [True, False, False], # Forward
            [False, True, False], # Turn Left
            [False, False, True]  # Turn Right
        ]
        self.observation_space = spaces.Box(low=0, high=255, shape=(64, 64, 1), dtype=np.uint8)

    def step(self, action):
        # Frame skip of 4 means the bot acts every 4 frames
        reward = self.game.make_action(self.actions[action], 4)
        done = self.game.is_episode_finished()
        if not done:
            state = self.game.get_state().screen_buffer
            state = cv2.resize(state, (64, 64))
            state = np.expand_dims(state, axis=-1)
        else:
            state = np.zeros(self.observation_space.shape, dtype=np.uint8)
        return state, reward, done, False, {}

    def reset(self, seed=None, options=None):
        self.game.new_episode()
        state = self.game.get_state().screen_buffer
        state = cv2.resize(state, (64, 64))
        state = np.expand_dims(state, axis=-1)
        return state, {}

    def close(self):
        self.game.close()

def run_survival():
    print("--- HEALTH GATHERING SUPREME ---")
    print("The bot must find health kits in a toxic maze to survive.")
    env = VizDoomHealth(render=False)
    
    print("Training the Survivalist (20,000 steps)...")
    model = PPO("CnnPolicy", env, verbose=1, learning_rate=0.0003, n_steps=1024)
    model.learn(total_timesteps=20000)
    model.save("vizdoom_ppo_health")
    env.close()
    
    print("\nTRAINING COMPLETE. Watch the bot hunt for health!")
    render_env = VizDoomHealth(render=True)
    for ep in range(5):
        obs, _ = render_env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs)
            obs, reward, done, truncated, info = render_env.step(action)
            time.sleep(0.02) # Human-readable speed
        print(f"Survival Run {ep+1} finished.")
    render_env.close()

if __name__ == "__main__":
    run_survival()
