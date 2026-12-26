# Model
from modelComponent.chessBoardModel import ChessBoardModel
from modelComponent.moveCommand import MoveCommand, move_command_to_uci
from modelComponent.openingMoveNodeProtocal import OpeningMoveNodeProtocal

# Enum
from appEnums import Player, GameState, MoveCommandType

# Multi Process
import rust_compute

# This is tuned for the Mac M4 Pro Chip
# Thread Count is set to the number of Performance Cores to avoid 
# Heterogeneous Thread Migration between Performance and Efficiency
THREAD_COUNT = 8
GAME_TIME = 10

# Controller 
class ChessGameModel():
    def __init__(self, humanPlayers: list[Player], chessBoard: list[list[ChessBoardModel]], 
        openingHandBook: OpeningMoveNodeProtocal):
        self.chessBoard = chessBoard

        # Set Human Player
        self.humanPlayers = humanPlayers

        # Game Turn - Chess Board Turn may be different due to backtracking
        self.gamePlayerTurn = Player.WHITE

        # Set Player Lose
        self.gameState = GameState.PLAYING

        # Opening Handbook - Node Represents Current Move
        self.currOpeningMove = openingHandBook

        # Rust Chess Engine
        self.game_engine = rust_compute.ChessGame(THREAD_COUNT, GAME_TIME)
    
    # Move Piece
    def movePiece(self, cmd: MoveCommand):
        # Move the Chess Piece
        if cmd and cmd.moveType != MoveCommandType.NULL: 
            # Update Rust BE 
            uci_cmd = move_command_to_uci(cmd)
            self.game_engine.update_workers(uci_cmd)

            # Update FE 
            self.chessBoard.movePiece(cmd)

        if self.currOpeningMove:
            self.currOpeningMove = self.currOpeningMove.stepForward(cmd)

        # Compute EndGame
        self.gamePlayerTurn = ChessBoardModel.opponent(self.gamePlayerTurn)

        # Three Move Repetition Draw
        if self.chessBoard.checkThreeMoveRepetiton():
            self.gameState = GameState.DRAW
            return

        # No Moves - Determine Checkmate or Draw
        if len(self.chessBoard.allValidMoves()) == 0:
            if self.gamePlayerTurn == Player.WHITE:
                if self.chessBoard.inCheck():
                    self.gameState = GameState.BLACKWIN
                else:
                    self.gameState = GameState.DRAW
            else:
                if self.chessBoard.inCheck():
                    self.gameState = GameState.WHITEWIN
                else:
                    self.gameState = GameState.DRAW

    # Validate Move
    def validateMove(self, initRow: int, initCol: int, targetRow: int, 
        targetCol: int, player: Player) -> MoveCommand:
        # It's not your turn to move
        if player != self.gamePlayerTurn:
            return None

        return self.chessBoard.validateMove(initRow, initCol, targetRow, targetCol, player)

    # Take Opponent Turn
    def computeBestMove(self) -> MoveCommand:
        # 1. Look for book moves first
        if self.currOpeningMove and self.currOpeningMove.hasSubsequentCmd():
            return self.currOpeningMove.randomSubsequentCmd()
        
        # 2. Fallback to Rust Engine Compute if we're out of the opening handbook
        uci_move = self.game_engine.compute_next_move()
        return self.chessBoard.uci_to_move_command(uci_move)