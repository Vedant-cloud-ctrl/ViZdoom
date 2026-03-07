import vizdoom as vzd
import random
import time
import os

def test_vizdoom():
    # Create DoomGame instance
    game = vzd.DoomGame()

    # Load the configuration file (basic scenario)
    # The scenario files are usually in the vizdoom package directory
    scenarios_path = os.path.join(os.path.dirname(vzd.__file__), "scenarios")
    config_file = os.path.join(scenarios_path, "basic.cfg")
    
    if not os.path.exists(config_file):
        print(f"Error: Could not find config file at {config_file}")
        return

    game.load_config(config_file)
    
    # Set window visibility to True so we can see it perform
    game.set_window_visible(True)
    
    # Initialize the game
    game.init()

    # Define the actions: [Shoot, Left, Right]
    actions = [[True, False, False], [False, True, False], [False, False, True]]

    # Run for a few episodes
    episodes = 2
    for i in range(episodes):
        game.new_episode()
        while not game.is_episode_finished():
            state = game.get_state()
            img = state.screen_buffer
            misc = state.game_variables
            
            # Perform a random action
            reward = game.make_action(random.choice(actions))
            
            print(f"State #{state.number}, Reward: {reward}")
            time.sleep(0.02) # Slow it down a bit so it's visible

        print(f"Episode {i} finished. Total reward: {game.get_total_reward()}")

    game.close()

if __name__ == "__main__":
    test_vizdoom()
