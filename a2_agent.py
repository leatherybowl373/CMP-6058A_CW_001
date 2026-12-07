"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

@aim : To implement the game of Hinger, a two-player game played on a 5x5 grid,
 where players take turns to place their pieces on the board. 
 The goal is to create regions of connected pieces 
 and to maximize the number of regions while minimizing the opponent's regions.
@author: B13 (100430639, 100432516, 100463712, and 100463800)
@date:   04/12/2026.
"""
from a1_state import State

class Agent:
    """
    A class to represent a player agent in the game of Hinger.

    Attributes :
    - name : str
        The name of the agent.
    - modes : list
        A list of modes that the agent can operate in
    """
    def __init__(self, name):
        """
        Initialises the Agent using a name,
        name defaults to "Agent" if not specified
        """
        self.name = name if name else "Agent"
    def __str__(self):
        """
        Returns a string representation of the agent
        """
        return f"Agent name : {self.name}, playing on modes : {self.modes}"

    def next_move(self, state, mode):

        if mode == "minimax":

            best_move = None
            best_score = float("-inf")

            for child, move in state.successors():

                score = self.minimax(
                    child,
                    4,
                    False
                )

                if score > best_score:
                    best_score = score
                    best_move = move

            return best_move
        elif mode == "alphabeta":

            best_move = None
            best_score = float("-inf")

            for child, move in state.successors():

                score = self.alphabeta(
                    child,
                    4,
                    float("-inf"),
                    float("inf"),
                    False
                )

                if score > best_score:
                    best_score = score
                    best_move = move

            return best_move
    
    def evaluate(self, state):
        """
        Evaluates the given state and returns a score.
        """
        assert type(state) == State, "state must be of type State"

        hingers, hinger_cells = state.numHingers()

        return (
            100 * hingers
            - len(state.activeCells())
        )
    
    def minimax(self, state, depth, maximizing):

        if depth == 0 or len(state.activeCells()) == 0:
            return self.evaluate(state)

        if maximizing:

            best = float("-inf")

            for child, move in state.successors():

                value = self.minimax(
                    child,
                    depth - 1,
                    False
                )

                best = max(best, value)

            return best

        else:

            best = float("inf")

            for child, move in state.successors():

                value = self.minimax(
                    child,
                    depth - 1,
                    True
                )

                best = min(best, value)

            return best

    def alphabeta(self, state, depth, alpha, beta, maximizing=True):
        """
        Minimax with alpha-beta pruning.
        alpha: best score the maximiser can already guarantee
        beta:  best score the minimiser can already guarantee
        """
        if depth == 0 or len(state.activeCells()) == 0:
            return self.evaluate(state)

        if maximizing:
            best = float("-inf")
            for child, move in state.successors():
                value = self.alphabeta(child, depth - 1, alpha, beta, False)
                best = max(best, value)
                alpha = max(alpha, best)
                if alpha >= beta:   # minimiser would never allow this branch
                    break
            return best
        else:
            best = float("inf")
            for child, move in state.successors():
                value = self.alphabeta(child, depth - 1, alpha, beta, True)
                best = min(best, value)
                beta = min(beta, best)
                if alpha >= beta:   # maximiser would never allow this branch
                    break
            return best

def tester():
    agent = Agent("B13")
    agent.modes = ["minimax", "alphabeta"]

    print("\nAgent:")
    print(agent)

    board = [
        [1, 0, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0]
    ]

    state = State(board)

    print("\nGame State:")
    print(state)

    print("\nNumber of regions:")
    print(state.numRegions())

    print("\nNumber of hingers:")
    print(state.numHingers())

    print("\nEvaluation score:")
    try:
        print(agent.evaluate(state))
    except Exception as e:
        print("Evaluate failed:", e)

    print("\nSuccessor moves:")
    for successor, move in state.successors():
        print(f"Move {move}")
        print(successor)

    print("\nTesting minimax:")
    try:
        result = agent.minimax(
            state,
            depth=2,
            maximizing=True
        )
        print("Minimax result:", result)
    except Exception as e:
        print("Minimax failed:", e)

    print("\nTesting next_move:")
    try:
        move = agent.next_move(
            state,
            "minimax"
        )
        print("Chosen move:", move)
    except Exception as e:
        print("next_move failed:", e)

    print("\nTesting empty board:")

    empty_board = [
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0]
    ]

    empty_state = State(empty_board)

    try:
        print(
            "Evaluation:",
            agent.evaluate(empty_state)
        )
    except Exception as e:
        print("Failed:", e)

    print("\nTests complete.")

if __name__ == "__main__":
    tester()