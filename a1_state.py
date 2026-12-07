"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

@aim : To implement the game of Hinger, 
a two-player game played on a 5x5 grid, 
where players take turns to place their pieces on the board. 
The goal is to create regions of connected pieces and 
to maximize the number of regions while minimizing the opponent's regions.
@author: B13 (100430639, 100432516, 100463712, and 100463800)
@date:   04/12/2026
"""

class State :
    """
    A class to represent the state of the game of Hinger.

    Attributes :
    - board : list
        A 5x5 list representing the Hinger board, where each element is a string
    
    Methods :
    - __init__(self, board) :
        Initializes the State object with a given Hinger board.
    - __str__(self) :
        Returns a string representation of the board.
    - move(self, move) :
        Moves a piece on the board based on the given move.
    - successors(self) :
        Generates all possible successor states from the current state.
    - neighbours(self, row, col) :
        Generates the neighboring cells of a given cell (row, col).
    - numRegions(self) :
        Counts the number of regions inside of a state.
    - numHingers(self) :
        Counts the number of Hingers inside of a state.
    - isActive(self, row, col) :
        Checks if a cell is active (i.e., has a value of 1).
    - inBounds(self, row, col) :
        Checks if a cell is within the bounds of the board.
    """

    def __init__(self, board):
        """
        Initialize the State object with given Hinger board
        """
        assert type(board) == list, "Board must be of type list"
        assert len(board) == 5, "Board must have 5 rows"
        assert len(board[0]) == 5, "Board must have 5 columns"

        self.grid = board

    def __str__(self):
        """
        Return a string representation of the board
        """
        board_str = ""
        for row in self.grid:
            board_str += " ".join(str(cell) for cell in row) + "\n"
        return board_str

    def move(self, move):
        """
        Move a piece on the board
        """
        assert type(move) == str
        assert len(move) == 1

        int_letter = ord(move.upper()) - 65

        assert 0 <= int_letter < 25

        row = int_letter // 5
        col = int_letter % 5

        state_copy = [r.copy() for r in self.grid]

        if state_copy[row][col] == 0:
            state_copy[row][col] = 1
        else:
            state_copy[row][col] = 0

        return State(state_copy)

    def successors(self):
        """
        Generate all possible successor states from the current state
        """
        for row in range(5):
            for col in range(5):
                if self.grid[row][col] > 0:
                    letter = chr(row * 5 + col + 65)
                    yield [self.move(letter), letter]

    def neighbours(self, row, col):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue

                nr = row + dr
                nc = col + dc

                if 0 <= nr < 5 and 0 <= nc < 5:
                    yield nr, nc

    def numRegions(self):
        """
        Counts the number of regions inside of a state
        """
        visited = set()
        regions = 0

        for row in range(5):
            for col in range(5):

                if not self.isActive(row, col) or (row, col) in visited:
                    continue

                regions += 1

                stack = [(row, col)]

                while stack:
                    r, c = stack.pop()

                    if (r, c) in visited:
                        continue

                    visited.add((r, c))

                    for nr, nc in self.neighbours(r, c):
                        if self.isActive(nr, nc) and (nr, nc) not in visited:
                            stack.append((nr, nc))

        return regions

    def numHingers(self):
        """
        Counts the number of Hingers inside of a state
        """
        regions = self.numRegions()
        hingers = []
        hingers_count = 0

        for row in range(5):
            for col in range(5):
                if self.isActive(row, col):
                    new_state = self.move(chr(row * 5 + col + 65))
                    new_regions = new_state.numRegions()
                    if new_regions > regions:
                        hingers.append(chr(row * 5 + col + 65))
                        hingers_count += 1
    
        return hingers_count, hingers

    #utility functions

    def isActive(self, row, col):
        """
        Check if a cell is active (i.e., has a value of 1)
        """
        return self.grid[row][col] == 1

    def inBounds(self, row, col):
        """
        Check if a cell is within the bounds of the board
        """
        return 0 <= row < 5 and 0 <= col < 5

    def activeCells(self):
        """
        Returns a list of active cells in the board
        """
        active_cells = []
        for row in range(5):
            for col in range(5):
                if self.isActive(row, col):
                    active_cells.append((row, col))
        return active_cells

    

def tester():
    board = [
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0]
    ]

    state = State(board)
    print(state)

    new_state = state.move("Y")
    print(new_state)

    print("Successor states:")
    for successor in new_state.successors():
        print(successor[0], "with move:", successor[1])

    board = [
        [1, 0, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0]
    ]

    state = State(board)

    print(state.numRegions())
    print(state.numHingers())

if __name__ == "__main__":
    tester()

