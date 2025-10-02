from game_env import GameEnv
from game_state import GameState

"""
solution.py

"""


class Solver:

    def __init__(self, game_env: GameEnv):
        # TODO: Define any class instance variables you require (e.g. dictionary mapping state to VI value) here.
        self.game_env: GameEnv  = game_env
        self.ql_iterations = 0
        self.ql_epsilon = None
        # Get terminal and valid states seperately
        # set to remove duplicate values
        self.terminal_states = set()
        self.states = set()
        self.all_states = []
        
        self.transition_table = {}
        self.values = {}
        
        self.converged = False
        # initialise policy arbitrarily -> but we don't have any at the moment
        # maybe do it later on.
        self.policy = {}     
        
        self.iteration_count = 0
        

    @staticmethod
    def get_student_number():
        """Please enter your student number as a return string to this method."""
        return "48829678"

    @staticmethod
    def get_testcases():
        return [1, 2, 3, 4, 5]
        # return [1, 2]

    @staticmethod
    def get_solution():
        # return ["value_iteration", "policy_iteration", "q-learning"]
        return ["value_iteration", "policy_iteration"]

    # === Value Iteration ==============================================================================================

    def vi_initialise(self):
        all_states = self._get_reachable_states_bfs()
        self.all_states = all_states
        # print(f"DEBUG vi_initialise: Total states from BFS: {len(all_states)}")
        
        self.terminal_states = set()
        self.states = set()
        
        for state in all_states:
            if self.game_env.is_solved(state):
                self.terminal_states.add(state)
                # Goal state has value 0  basically
                self.values[state] = 0.0
                
            elif self.game_env.is_game_over(state):
                self.terminal_states.add(state)
                # game over penalty over here 
                self.values[state] = -self.game_env.game_over_penalty
                
            else:
                self.states.add(state)
                # Non-terminal states start at 0
                self.values[state] = 0.0
        
        # print(f"DEBUG vi_initialise: Non-terminal states: {len(self.states)}")
        # print(f"DEBUG vi_initialise: Terminal states: {len(self.terminal_states)}")

        # rest of the code builds the transition table

        # Build the transition table and store it
        # we exclude terminal states because we want states to terminal state
        # not a terminal state -> to next action, [No]
        for state in self.states:
            self.transition_table[state] = {}
            for action in self.game_env.ACTIONS:
                self.transition_table[state][action] = self._get_transition_outcomes(state, action)
        
        self.last_diff = float('inf')
        
    def vi_is_converged(self):
        # just check if we've done at least one iteration 
        # and that the difference is below epsilon
        return self.iteration_count > 0 and self.last_diff < self.game_env.epsilon

    def vi_iteration(self):
        self.iteration_count += 1
        self.old_values = self.values.copy()
        new_values = {}
        new_policy = {}
        max_diff = 0.0

        # Only update non-terminal states
        for state in self.states:
            best_q = -float("inf")
            best_action = None
            
            # find a way to skip invalid actuions maybe

            for action in GameEnv.ACTIONS:
                if action not in self.transition_table[state] or not self.transition_table[state][action]:
                    # Skip invalid actions
                    continue  
                Q_VALUE = 0
                for next_state, prob, reward, is_terminal in self.transition_table[state][action]:
                    Q_VALUE += prob * (reward + self.game_env.gamma * self.old_values.get(next_state, 0.0))
                if Q_VALUE > best_q:
                    best_q = Q_VALUE
                    best_action = action

            # only update if we found a valid action and its
            # good for optimisation
            if best_action is not None:
                new_values[state] = best_q
                new_policy[state] = best_action
                diff = abs(new_values[state] - self.old_values.get(state, 0.0))
                if diff > max_diff:
                    max_diff = diff

        # update after sweep
        for state in new_values: self.values[state] = new_values[state]
        self.policy.update(new_policy)

        # keep the max_diff for convergence check
        self.last_diff = max_diff

    def vi_plan_offline(self):
        """
        Plan using Value Iteration.
        """
        # !!! In order to ensure compatibility with tester, you should not modify this method !!!
        self.vi_initialise()
        while True:
            self.vi_iteration()

            # NOTE: vi_iteration is always called before vi_is_converged
            if self.vi_is_converged():
                break

    def vi_get_state_value(self, state: GameState):
        """
        Retrieve V(s) for the given state.
        :param state: the current state
        :return: V(s)
        """
        #
        # TODO: Implement code to return the value V(s) for the given state (based on your stored VI values) here. If a
        #  value for V(s) has not yet been computed, this function should return 0.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        #
        return self.values.get(state, 0.0)

    def vi_select_action(self, state: GameState):
        # First check if we have a pre-computed policy
        if state in self.policy:
            return self.policy[state]
        
        # Otherwise compute best action on the fly if we really have to
        best_action = None
        best_q = -float('inf')
        
        for action in self.game_env.ACTIONS:
            # Check if this state-action pair exists in transition table
            if state in self.transition_table and action in self.transition_table[state]:
                outcomes = self.transition_table[state][action]
            else:
                # Trying to compute outcomes for this state-action pair
                outcomes = self._get_transition_outcomes(state, action)
                # Skip invalid actions
            if not outcomes:  
                continue
                
            q_value = 0
            for next_state, prob, reward, is_terminal in outcomes:
                q_value += prob * (reward + self.game_env.gamma * self.values.get(next_state, 0.0))
            
            if q_value > best_q:
                best_q = q_value
                best_action = action
        
        return best_action if best_action else list(self.game_env.ACTIONS)[0]

    # === Policy Iteration =============================================================================================

    def pi_initialise(self):
        """
        Initialise any variables required before the start of Policy Iteration.
        """
        #
        # TODO: Implement any initialisation for Policy Iteration (e.g. building a list of states) here. You should not
        #  perform policy iteration in this method.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        #
        all_states = self._get_reachable_states_bfs()
        self.all_states = all_states
        
        self.terminal_states = set()
        self.states = set()
        
        # Initialising values
        self.values = {}
        for state in all_states:
            if self.game_env.is_solved(state):
                self.terminal_states.add(state)
                self.values[state] = 0.0
            elif self.game_env.is_game_over(state):
                self.terminal_states.add(state)
                self.values[state] = -self.game_env.game_over_penalty
            else:
                self.states.add(state)
                self.values[state] = 0.0
        
        # Building transition table for non-terminal states
        self.transition_table = {}
        for state in self.states:
            self.transition_table[state] = {}
            for action in self.game_env.ACTIONS:
                self.transition_table[state][action] = self._get_transition_outcomes(state, action)
                
        # Initialise policy stochatically
        for state in self.states:
            for action in self.game_env.ACTIONS:
                if self.transition_table[state][action]:
                    # pick it
                    self.policy[state] = action
                    # move on to the next state
                    break

    def pi_is_converged(self):
        """
        Check if Policy Iteration has reached convergence.
        :return: True if converged, False otherwise
        """
        if not hasattr(self, "old_policy"): return False
        
        for state in self.states:
            if self.policy.get(state) != self.old_policy.get(state):
                return False
        return True

    def pi_iteration(self):
        """
        Perform a single iteration of Policy Iteration (i.e. perform one step of policy evaluation and one step of
        policy improvement).
        """
        #
        # TODO: Implement code to perform a single iteration of Policy Iteration (evaluation + improvement) here.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        #
        # Policy Evaluation
        self.old_policy = self.policy.copy()
        
        while True:
            old_values = self.values.copy()
            
            for state in self.states:
                # get the action from the current policy
                action = self.policy[state]
                
                VALUE = 0
                for next_state, prob, reward, is_terminal in self.transition_table[state][action]:
                    VALUE += prob * (reward + self.game_env.gamma * old_values.get(next_state, 0.0))
                
                # updatign values for improvement later on
                self.values[state] = VALUE
                
            max_diff = max(abs(self.values[state] - old_values[state]) for state in self.states) if self.states else 0
            if max_diff < self.game_env.epsilon: break
            
        # Policy improvement
        newbie_policy = {}
        for state in self.states:
            best_q = -float("inf")
            best_action = None
            
            for action in self.game_env.ACTIONS:
                output = self.transition_table[state][action]
                # skip None transitive/terminal states
                if not output: continue
                Q_VALUE = 0
                
                for next_state, prob, reward, is_terminal in output:
                    Q_VALUE += prob * (reward + self.game_env.gamma * self.values.get(next_state, 0.0))
                    
                if Q_VALUE > best_q: 
                    best_q = Q_VALUE
                    best_action = action
            
            newbie_policy[state] = best_action
        self.policy = newbie_policy
                
    def pi_plan_offline(self):
        """
        Plan using Policy Iteration.
        """
        # !!! In order to ensure compatibility with tester, you should not modify this method !!!
        self.pi_initialise()
        while True:
            self.pi_iteration()

            # NOTE: pi_iteration is always called before pi_is_converged
            if self.pi_is_converged():
                break

    def pi_select_action(self, state: GameState):
        """
        Retrieve the optimal action for the given state (based on values computed by Policy Iteration).
        :param state: the current state
        :return: optimal action for the given state (element of GameEnv.ACTIONS)
        """
        # if its there
        if state in self.policy:
            return self.policy[state]
        
        # if we can get a transition
        for action in self.game_env.ACTIONS:
            outcomes = self._get_transition_outcomes(state, action)
            if outcomes: return action
        
        # return random action otherwise
        # this is usually at the very beginning though, where policies are stochastic
        return list(self.game_env.ACTIONS)[0]

    # === Q-Learning =============================================================================================

    def ql_initialise(self):
        """
        Initialise any variables required before the start of Q-Learning.
        """
        #
        # TODO: Implement any initialisation for Q-Learning (e.g. building a list of states) here. You should not
        #         #  perform q-learning in this method.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        #
        pass

    def ql_iteration(self):
        """
        Perform a single iteration of Q-Learning (i.e. begin from init_state and run one episode, i.e. till the agent
        reaches a terminal state).
        """
        #
        # TODO: Implement code to perform a single iteration of Q-Learning here.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        # You should also perform "self.ql_iterations += 1" at the start of an iteration and "self.ql_epsilon_decay()"
        # at the end of an iteration.
        #
        self.ql_iterations += 1
        self.ql_epsilon_decay()

    def ql_epsilon_decay(self):
        """
        Decay the epsilon-greedy value for Q-Learning to choose between exploration vs exploitation.
        """
        self.ql_epsilon = max(
            self.game_env.ql_epsilon_end,
            self.game_env.ql_epsilon_start
            * (self.game_env.ql_epsilon_decay**self.ql_iterations),
        )

    def ql_plan_offline(self):
        """
        Plan using Q-Learning.
        """
        # !!! In order to ensure compatibility with tester, you should not modify this method !!!
        self.ql_initialise()
        while True:
            self.ql_iteration()

    def ql_select_action(self, state: GameState):
        """
        Retrieve the optimal action for the given state (based on values computed by Q-Learning).
        :param state: the current state
        :return: optimal action for the given state (element of GameEnv.ACTIONS)
        """
        #
        # TODO: Implement code to return the optimal action for the given state (based on your stored QL policy) here.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        #
        pass

    def ql_get_state_action_value(self, state: GameState, action: str):
        """
        Retrieve the Q-value for a given state-action pair.
        :param state: the current state
        :param action: the current action
        """
        #
        # TODO: Implement code to return the Q-value for a given state-action pair (based on the learned Q-values) here.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        #
        pass
    
    #  === Private methods =============================================================================================
    def _get_reachable_states_bfs(self):
        init_state = self.game_env.get_init_state()
        reached = {init_state}
        queue = [init_state]
        
        while queue:
            # Pop it from the front
            current_state = queue.pop(0)
            
            # Try all actions
            for action in self.game_env.ACTIONS:
                outcomes = self._get_transition_outcomes(current_state, action)
                
                for next_state, p, r, terminal in outcomes:
                    if next_state not in reached:
                        reached.add(next_state)
                        if not terminal: 
                            queue.append(next_state)
                        
        return reached
         
    def _add_outcome(self, outcomes, state, action, movement, direction, prob, trapdoor_open=False):
        # Optimised for readability later on
       collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=trapdoor_open)
       reward = self._get_reward(action, collision, game_over)
       is_terminal = game_over or self.game_env.is_solved(next_state)
       outcomes.append((next_state, prob, reward, is_terminal))
        
    def _get_transition_outcomes(self, state, action):
        """
        Returns list of (next_state, probability, reward, is_terminal) for given state and action.
        """
        if not (0 < state.row < self.game_env.n_rows - 1 and 0 < state.col < self.game_env.n_cols - 1):
            return []  # State is at boundary, shouldn't happen but be safe
        standing_tile = self.game_env.grid_data[state.row + 1][state.col]
        
        if action in {self.game_env.WALK_LEFT, self.game_env.WALK_RIGHT, self.game_env.JUMP}:
            if standing_tile not in {self.game_env.TRAPDOOR, self.game_env.SOLID_TILE, self.game_env.LADDER_TILE}:
                # Prerequisite not satisfied - can only walk/jump on trapdoors, solids, or ladders
                return []
        elif action == self.game_env.CLIMB:
            if self.game_env.grid_data[state.row][state.col] != self.game_env.LADDER_TILE:
                # Prerequisite not satisfied - must be at ladder to climb
                return []
        else:
            if standing_tile not in {self.game_env.AIR_TILE, self.game_env.LADDER_TILE, self.game_env.TRAPDOOR, self.game_env.CHEESE_TRAP}:
                # Prerequisite not satisfied - can only drop through air, trapdoor (if open), ladder, or cheese trap
                return []
        
        outcomes = []
        
        # Compute probabilistic actions for the drop action 
        if action == self.game_env.DROP:
            current_tile = self.game_env.grid_data[state.row][state.col]
        
            if current_tile == self.game_env.LADDER_TILE:
                # Outcome 1: slip 2 down
                prob1 = self.game_env.ladder_fall_prob
                movement = (2, 0)
                direction = (1, 0)
                
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob1, reward, is_terminal))
                # Outcome 2: drop 1 down
                prob2 = 1 - self.game_env.ladder_fall_prob
                movement = (1, 0)
                direction = (1, 0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob2, reward, is_terminal))
            else: # Air, Trapdoor or Cheese Trap tile.
                # One outcome: drop 1 down
                prob = 1.0
                movement = (1,0)
                direction = (1, 0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob, reward, is_terminal))
        
        # Compute probabilistic actions for the climb action 
        elif action == self.game_env.CLIMB:
            current_tile = self.game_env.grid_data[state.row][state.col]
            if current_tile == self.game_env.LADDER_TILE:
                # Outcome 1: slip 2 down
                prob1 = self.game_env.ladder_fall_prob
                movement = (2, 0) # go down by 2
                direction = (1, 0) # going down the row
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob1, reward, is_terminal))
                
                # Outcome 2: climb up 1
                prob2 = 1 - self.game_env.ladder_fall_prob
                movement = (1, 0)
                direction = (-1, 0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob2, reward, is_terminal))
        
        # Compute probabilistic actions for the jump action 
        elif action == self.game_env.JUMP:
            if standing_tile in {self.game_env.LADDER_TILE, self.game_env.SOLID_TILE}:
                # outcome 1: Jump by 2
                prob1 = self.game_env.jump_prob
                movement = (2, 0)
                direction = (-1, 0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob1, reward, is_terminal))
                
                # outcome 2: Jump by 1
                prob2 = 1 - self.game_env.jump_prob
                movement = (1, 0)
                direction = (-1, 0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob2, reward, is_terminal))
                
            elif standing_tile == self.game_env.TRAPDOOR:
                # outcome 1: Jump by 2 and trapdoor is closed
                prob1 = self.game_env.jump_prob * (1 - self.game_env.trapdoor_prob)
                movement = (2, 0)
                direction = (-1, 0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob1, reward, is_terminal))
                
                # outcome 2: Jump by 1 and trapdoor is closed
                prob2 = (1 - self.game_env.jump_prob) * (1 - self.game_env.trapdoor_prob)
                movement = (1, 0)
                direction = (-1, 0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob2, reward, is_terminal))
                
                # outcome 3: jump is skipped if trapdoor is opened
                prob3 = self.game_env.trapdoor_prob
                movement = (1, 0)
                direction = (1, 0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=True)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob3, reward, is_terminal))
        
        # Compute probabilistic actions for walking
        elif action in {self.game_env.WALK_LEFT, self.game_env.WALK_RIGHT}:
            
            direction = (0, -1) if action == self.game_env.WALK_LEFT else (0, 1)
            
            if standing_tile == self.game_env.LADDER_TILE:
                prob1 = self.game_env.walking_probs[0] * (1 - self.game_env.ladder_fall_prob)
                movement = (0, 0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob1, reward, is_terminal))
                
                prob2 = self.game_env.walking_probs[1] * (1 - self.game_env.ladder_fall_prob)
                movement = (0, 1)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob2, reward, is_terminal))
                
                prob3 = self.game_env.walking_probs[2] * (1 - self.game_env.ladder_fall_prob)
                movement = (0, 2)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob3, reward, is_terminal))
                
                prob4 = self.game_env.ladder_fall_prob
                movement = (2, 0)
                direction = (1, 0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob4, reward, is_terminal))
            
            elif standing_tile == self.game_env.TRAPDOOR:
                # Trapdoor does not open
                prob1 = self.game_env.walking_probs[0] * (1 - self.game_env.trapdoor_prob)
                # move by 0
                movement = (0, 0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob1, reward, is_terminal))
                
                prob2 = self.game_env.walking_probs[1] * (1 - self.game_env.trapdoor_prob)
                # move by 1
                movement = (0, 1)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob2, reward, is_terminal))
                
                prob3 = self.game_env.walking_probs[2] * (1 - self.game_env.trapdoor_prob)
                # move by 2
                movement = (0, 2)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob3, reward, is_terminal))
                
                # Trapdoor opens
                prob4 = self.game_env.trapdoor_prob
                movement = (1, 0)
                direction = (1, 0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=True)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob4, reward, is_terminal))
                
            else: # SOLID
                prob1 = self.game_env.walking_probs[0]
                movement = (0,0)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob1, reward, is_terminal))
                
                prob2 = self.game_env.walking_probs[1]
                movement = (0,1)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob2, reward, is_terminal))

                prob3 = self.game_env.walking_probs[2]
                movement = (0,2)
                collision, game_over, next_state = self.game_env.apply_movement(state, movement=movement, direction=direction, trapdoor_open=False)
                reward = self._get_reward(action, collision, game_over)
                is_terminal = game_over or self.game_env.is_solved(next_state)
                outcomes.append((next_state, prob3, reward, is_terminal))
        
        # in case some states are identical
        unique_outcomes = {}
        for next_state, prob, reward, is_terminal in outcomes:
            key = (next_state, reward, is_terminal)
            # aggregate numbers in case actions and states are the same
            # but with different probabilities.
            unique_outcomes[key] = unique_outcomes.get(key, 0) + prob
        
        return [(n, p, r, t) for (n, r, t), p in unique_outcomes.items()]
    
    def _get_reward(self, action, collision, game_over):
        reward = -1 * self.game_env.ACTION_COST[action]
        if collision:
            reward -= self.game_env.collision_penalty
        # no game over reward, otherwise its a termial state then
        # we only add those in init
        return reward