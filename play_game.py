import sys
import time

from game_env import GameEnv
from gui import Viewer

"""
play_game.py

"""


def main(arglist):
    if len(arglist) != 1:
        print("Running this file launches an interactive game session.")
        print("Usage: play_game.py [input_filename]")
        return -1

    input_file = arglist[0]

    game_env = GameEnv(input_file)
    viewer = Viewer(game_env)
    persistent_state = game_env.get_init_state()
    total_reward = 0

    # run simulation
    while True:
        viewer.update_state(persistent_state)
        print("Choose an action (wr, wl, j, c, d, q - quitting) >>", end=" ")
        a = input().strip()

        if 'q' in a:
            print('\nQuitting.')
            break
        valid, reward, new_state, terminal = game_env.perform_action(persistent_state, a, seed=time.time())
        if not valid:
            print('Action is invalid for the current state. Choose again.')
            continue
        else:
            persistent_state = new_state
        total_reward += reward

        if terminal:
            print(f'Received reward: {reward} | Total reward: {round(total_reward, 1)}')
            viewer.update_state(persistent_state)
            if reward > (-1 * game_env.game_over_penalty):
                print(f'Level completed with total reward of {round(total_reward, 1)} '
                      f'(target reward = {game_env.reward_max_tgt})')
                break
            else:
                print(f'Game Over, with total reward of {round(total_reward, 1)} '
                      f'(target reward = {game_env.reward_max_tgt})')
                break
        else:
            print(f'Received reward: {reward} | Total reward: {round(total_reward, 1)}', end='\r')


if __name__ == '__main__':
    main(sys.argv[1:])
