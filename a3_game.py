"""
Author : Elliot Ruff
"""

from a1_state import State
from a2_agent import Agent


def move_to_position(move):
    """
    Converts a move (A-Y) to a position (row, col) on the board.
    """
    idx = ord(move.upper()) - 65
    row = idx // 5
    col = idx % 5
    return row, col


def is_legal_move(state, move):
    """
    Checks if a move is legal.
    """
    if move == "Z":
        return True

    if len(move) != 1:
        return False

    move = move.upper()

    if move < "A" or move > "Y":
        return False

    row, col = move_to_position(move)

    return state.grid[row][col] > 0


def play(state, agentA, agentB):
    """
    Plays a game between two agents or humans.
    """
    scoreA = 100
    scoreB = 100

    players = [
        ("A", agentA),
        ("B", agentB)
    ]

    turn = 0

    while True:

        if len(state.activeCells()) == 0:
            break

        label, player = players[turn % 2]

        print("\nCurrent Board:")
        print(state)

        if player is None:

            move = input(
                f"Player {label} move (A-Y or Z): "
            ).upper()

        else:

            move = player.next_move(
                state,
                "minimax"
            )

            print(
                f"{player.name} chooses {move}"
            )

        # Immediate loss by declaring Z
        if move == "Z":

            if label == "A":
                winner = players[1][1]
            else:
                winner = players[0][1]

            print("Game ended by Z.")
            return winner.name if winner else "Human"

        # illegal move
        if not is_legal_move(state, move):

            print("Illegal move.")

            if label == "A":
                winner = players[1][1]
            else:
                winner = players[0][1]

            return winner.name if winner else "Human"

        row, col = move_to_position(move)

        cost = sum(
            1
            for nr, nc
            in state.neighbours(row, col)
            if state.isActive(nr, nc)
        )

        hingers, cells = state.numHingers()

        bonus = 100 if move in cells else 0

        state = state.move(move)

        if label == "A":
            scoreA += bonus - cost
        else:
            scoreB += bonus - cost

        turn += 1

    print("\nFinal Scores")
    print("Player A:", scoreA)
    print("Player B:", scoreB)

    if scoreA > scoreB:
        return players[0][1].name \
            if players[0][1] else "Human"

    if scoreB > scoreA:
        return players[1][1].name \
            if players[1][1] else "Human"

    return None

def tester():
    agentA = Agent("A13")
    agentB = Agent("B13")

    agentA.modes = ["minimax", "alphabeta"]
    agentB.modes = ["minimax", "alphabeta"]

    print("\nAgent A:")
    print(agentA)

    print("\nAgent B:")
    print(agentB)

    board = [
        [1, 0, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 1, 0],
        [1, 1, 1, 0, 1]
    ]

    state = State(board)

    winner = play(state, agentA, agentB)

    if winner is None:
        print("Game ended in a draw.")
    else:
        print(f"Winner: {winner}")

if __name__ == "__main__":
    tester()