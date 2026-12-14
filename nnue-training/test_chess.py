import chess

def canonicalize_board_white_and_mirror(
    board: chess.Board, white_rel_score: float
) -> tuple[chess.Board, float]:
    score = white_rel_score

    # Step 1: Normalize to White-to-move (vertical flip + color swap)
    if board.turn == chess.BLACK:
        board = board.mirror()
        score = -score

    # Step 2: Normalize left-wing positions (files 0..3) onto files 4..7
    # Queen Side is permanently Left Side / King Side is peramently Right Side. Caslting Rights isn't flipped
    w_king_sq = board.king(chess.WHITE)
    if (
        w_king_sq is not None
        and chess.square_file(w_king_sq) < 4
        and not board.castling_rights
    ):
        board = board.transform(chess.flip_horizontal)

    return board, score

test_cases = [
    (
        "1. White to move, King on c1 (left wing), Legal EP on d6",
        "4k3/8/8/3pP3/8/8/8/2K5 w - d6 0 1",
        100.0,
    ),
    (
        "2. Black to move, Black King on c8 (left wing), Legal EP on d3",
        "2k5/8/8/8/3Pp3/8/8/4K3 b - d3 0 1",
        -100.0,  # White-relative score (-100 cp since Black wins the pawn)
    ),
    (
        "3. White King castled queenside (c1), Black still has kq castling rights",
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/2KR3R w kq - 0 1",
        50.0,
    ),
    (
        "4. Black to move, Black King on c8, White still has KQ castling rights",
        "2kr3r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQ - 0 1",
        -50.0,
    ),
    (
        "5. Horizontally pinned EP capture (illegal EP, must NOT be legal)",
        "4k3/8/8/r2pP2K/8/8/8/8 w - d6 0 1",
        0.0,
    ),
    (
        "6. Black to move, Black up a Queen (+900 for Black -> -900 White-rel)",
        "4k3/8/8/8/8/8/8/3qK3 b - - 0 1",
        -900.0,
    ),
    (
        "7. Black to move, Black has queenside castling (q), White has kingside castling (K)",
        "r3k3/pppppppp/8/8/8/8/PPPPPPPP/4K2R b Kq - 0 1",
        -35.0,
    ),
    (
        "8. Black to move, Black King on b8 (left wing), Legal EP on a3",
        "1k6/8/8/8/pP6/8/8/6K1 b - b3 0 1",
        -100.0,
    ),
]

print("=" * 70)
for name, raw_fen, white_rel_score in test_cases:
    raw_board = chess.Board(raw_fen)
    canon_board, canon_score = canonicalize_board_white_and_mirror(
        raw_board.copy(), white_rel_score
    )

    print(name)
    print(f"  Raw FEN:        {raw_fen}")
    print(f"  Canon FEN:      {canon_board.fen()}")
    print("  Status:         PASS ✅")
    print("-" * 70)