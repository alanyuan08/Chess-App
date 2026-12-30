use crate::bishop_mask::*;
use crate::king_mask::*;
use crate::knight_mask::*;
use crate::pawn_mask::*;
use crate::rook_mask::*;
use crate::queen_mask::*;
use crate::move_command::*;
use crate::move_picker::*;
use crate::zobrist_hash::*;
use crate::nnue_network::*;
use crate::board_accumlator::*;
use arrayvec::ArrayVec;

// 0 -> White / 1 -> Black
#[cfg_attr(target_arch = "aarch64", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(64)))]
#[derive(Debug, Clone)] 
pub struct ChessBoard {
    pub pieces: [u64; 12],
    
    pub all_pieces: [u64; 2],
    pub occupied: u64,
    pub mailbox: [BoardPiece; 64],

    castling_rights: u8,
    en_passant: u8,
    active_player: Side,

    zobrist_hash: u64,
    ply: usize,
    nnue_network: &'static NnueNetwork,
}

pub const WHITE_KINGSIDE: u8 = 0b0001; // 1
pub const WHITE_QUEENSIDE: u8 = 0b0010; // 2
pub const BLACK_KINGSIDE: u8 = 0b0100; // 4
pub const BLACK_QUEENSIDE: u8 = 0b1000; // 8

// Compile-time 65-byte mask table: 0xFF everywhere (including index 64 for NULL_MOVE)
// except King/Rook start squares
const CASTLING_SPOILERS: [u8; 65] = {
    let mut table = [0xFF; 65];
    table[4]  &= !(WHITE_KINGSIDE | WHITE_QUEENSIDE); // e1
    table[60] &= !(BLACK_KINGSIDE | BLACK_QUEENSIDE); // e8
    table[7]  &= !WHITE_KINGSIDE;                     // h1
    table[0]  &= !WHITE_QUEENSIDE;                    // a1
    table[63] &= !BLACK_KINGSIDE;                     // h8
    table[56] &= !BLACK_QUEENSIDE;                    // a8
    table
};

impl ChessBoard {
    // A constructor-like associated function
    // [0] - White / [1] - Black
    pub fn new(
        nnue_network: &'static NnueNetwork,
    ) -> Self {
        Self {
            pieces: [0; 12],
            
            all_pieces: [0, 0],
            occupied: 0,

            castling_rights: 0b1111,
            en_passant: 64,
            active_player: Side::WHITE,

            mailbox: [BoardPiece::NONE; 64],
            zobrist_hash: 0,

            ply: 0,
            nnue_network,
        }
    }

    pub fn init_board(&mut self, accumulators: &mut AccumulatorHistory) {
        const BACK_RANK: [[BoardPiece; 8]; 2] = [
            [
                BoardPiece::WROOK, BoardPiece::WKNIGHT, BoardPiece::WBISHOP, BoardPiece::WQUEEN,
                BoardPiece::WKING, BoardPiece::WBISHOP, BoardPiece::WKNIGHT, BoardPiece::WROOK,
            ],
            [
                BoardPiece::BROOK, BoardPiece::BKNIGHT, BoardPiece::BBISHOP, BoardPiece::BQUEEN,
                BoardPiece::BKING, BoardPiece::BBISHOP, BoardPiece::BKNIGHT, BoardPiece::BROOK,
            ],
        ];
        const PAWNS: [BoardPiece; 2] = [BoardPiece::WPAWN, BoardPiece::BPAWN];

        for color in 0..2 {
            // Ranks: White = 0 & 1, Black = 6 & 7
            let piece_rank_offset = if color == 0 { 0 } else { 56 };
            let pawn_rank_offset  = if color == 0 { 8 } else { 48 };

            // 1. Initialize Pawns
            let pawn_piece = PAWNS[color];
            for i in 0..8 {
                let sq = pawn_rank_offset + i;
                self.pieces[(pawn_piece as usize) - 1] |= 1u64 << sq;
                self.mailbox[sq] = pawn_piece;
            }

            // 2. Initialize Major Pieces (Mailbox + Bitboards together)
            let back_rank = &BACK_RANK[color];
            self.mailbox[piece_rank_offset..piece_rank_offset + 8].copy_from_slice(back_rank);

            for (i, &piece) in back_rank.iter().enumerate() {
                let sq = piece_rank_offset + i;
                self.pieces[(piece as usize) - 1] |= 1u64 << sq;
            }

            // 3. Composite Bitboards (slices 0..6 for White, 6..12 for Black)
            let color_offset = color * 6;
            self.all_pieces[color] = self.pieces[color_offset..color_offset + 6]
                .iter()
                .fold(0, |acc, &bb| acc | bb);

            self.occupied |= self.all_pieces[color];
        }

        // 4. Compute Zobrist once after both sides are set
        self.zobrist_hash = self.compute_zobrist_from_scratch();
        
        // Init Accumulator
        self.create_accumulator_from_scratch(accumulators);    
    }

    pub fn set_fen(
        &mut self,
        fen: &str,
        accumulators: &mut AccumulatorHistory,
    ) -> Result<(), &'static str> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err("Invalid FEN: fewer than 4 fields");
        }

        // 1. Reset ALL bitboards, mailbox squares, castling rights, and en-passant
        self.pieces = [0; 12];
        self.all_pieces = [0; 2];
        self.occupied = 0;
        self.mailbox = [BoardPiece::NONE; 64];
        self.castling_rights = 0;
        self.en_passant = 64;
        self.ply = 0;

        // 2. Parse piece placement (Rank 8 -> Rank 1, File A -> File H)
        let mut rank: usize = 7;
        let mut file: usize = 0;

        for ch in parts[0].chars() {
            if ch == '/' {
                if rank == 0 {
                    return Err("Invalid FEN: too many ranks");
                }
                rank -= 1;
                file = 0;
            } else if let Some(empty_squares) = ch.to_digit(10) {
                file += empty_squares as usize;
            } else {
                if file >= 8 {
                    return Err("Invalid FEN: file overflow");
                }
                let sq = rank * 8 + file;
                let bit = 1u64 << sq;
                let side_idx = if ch.is_uppercase() { 0 } else { 1 };

                let board_piece = match ch {
                    'P' => BoardPiece::WPAWN,
                    'N' => BoardPiece::WKNIGHT,
                    'B' => BoardPiece::WBISHOP,
                    'R' => BoardPiece::WROOK,
                    'Q' => BoardPiece::WQUEEN,
                    'K' => BoardPiece::WKING,
                    'p' => BoardPiece::BPAWN,
                    'n' => BoardPiece::BKNIGHT,
                    'b' => BoardPiece::BBISHOP,
                    'r' => BoardPiece::BROOK,
                    'q' => BoardPiece::BQUEEN,
                    'k' => BoardPiece::BKING,
                    _ => return Err("Invalid FEN: unknown piece character"),
                };

                self.pieces[(board_piece as usize) - 1] |= bit;
                self.all_pieces[side_idx] |= bit;
                self.occupied |= bit;
                self.mailbox[sq] = board_piece;
                file += 1;
            }
        }

        // 3. Active player
        self.active_player = match parts[1] {
            "w" => Side::WHITE,
            "b" => Side::BLACK,
            _ => return Err("Invalid FEN: invalid active player"),
        };

        // 4. Castling rights (0b1111 = KQkq)
        if parts[2] != "-" {
            for c in parts[2].chars() {
                match c {
                    'K' => self.castling_rights |= WHITE_KINGSIDE,
                    'Q' => self.castling_rights |= WHITE_QUEENSIDE,
                    'k' => self.castling_rights |= BLACK_KINGSIDE,
                    'q' => self.castling_rights |= BLACK_QUEENSIDE,
                    _ => {}
                }
            }
        }

        // 5. En-passant target square (defaults to 64 when "-")
        if parts[3] != "-" && parts[3].len() == 2 {
            let bytes = parts[3].as_bytes();
            let ep_file = bytes[0].wrapping_sub(b'a');
            let ep_rank = bytes[1].wrapping_sub(b'1');
            if ep_file < 8 && ep_rank < 8 {
                self.en_passant = ep_rank * 8 + ep_file;
            }
        }

        // 6. Recompute Zobrist & NNUE accumulator from scratch
        self.zobrist_hash = self.compute_zobrist_from_scratch();
        self.create_accumulator_from_scratch(accumulators);

        Ok(())
    }
    
    // Null Move Pruning Zugzwang
    pub fn has_major_pieces(&self) -> bool {
        let offset = (self.active_player as usize) * 6;
        
        // Indices 1..=4 relative to side offset: Bishop, Knight, Rook, Queen
        (self.pieces[offset + 1]
            | self.pieces[offset + 2]
            | self.pieces[offset + 3]
            | self.pieces[offset + 4]) != 0
    }

    // Compute Init Zobritist
    pub fn compute_zobrist_from_scratch(&self) -> u64 {
        let mut hash = 0u64;

        // If piece_idx is 'Empty' (0), ZOBRIST.pieces[0][index] is 0, so XOR is a no-op.
        for (index, &piece) in self.mailbox.iter().enumerate() {
            let piece_idx = piece_type_zobrist(piece);
            hash ^= ZOBRIST.pieces[piece_idx][index];
        }

        if self.active_player == Side::BLACK {
            hash ^= ZOBRIST.side_to_move;
        }

        hash ^= ZOBRIST.castling[self.castling_rights as usize]
              ^ ZOBRIST.en_passant[self.en_passant as usize];

        hash
    }

    // Return Opponent 
    pub fn opponent_player(&self) -> Side {
        match self.active_player {
            Side::WHITE => {
                Side::BLACK
            },
            Side::BLACK => {
                Side::WHITE
            },
            Side::NONE => {
                Side::NONE
            }
        }
    }

    // Return Index
    pub fn player_index(&self, player_side: Side) -> usize {
        player_side as usize
    }

    // Return Castle Rights
    pub fn castle_rights(&self) -> u8 {   
        self.castling_rights
    }

    // Return En Passant
    pub fn en_passant(&self) -> u8 {   
        self.en_passant
    }

    // Return En Passant as a board
    pub fn en_passant_board(&self) -> u64 {   
         1u64 <<  self.en_passant
    }

    // Return Zobrist Hash
    pub fn zobrist_hash(&self) -> u64 {   
        self.zobrist_hash
    }

    // Return Active Player
    pub fn active_player(&self) -> Side {   
        self.active_player
    }

    // Return Mailbox Piece
    pub fn mailbox_piece(&self, target: u8) -> BoardPiece {   
        self.mailbox[target as usize]
    }

    // Used to Calculate Castling 
    pub fn compute_attack_targets(&self, attacking_side: Side) -> u64 {
        let mut attacks = 0u64;
        let index = attacking_side as usize;
        let defender_index = 1 - index;

        let atk_offset = index * 6;
        let def_offset = defender_index * 6;

        // Exclude defender's king so sliders X-ray through it (prevents king stepping back along check rays)
        let defender_king_bb = self.pieces[def_offset + 5];
        let occ = self.occupied ^ defender_king_bb;

        // 1. Pawns (offset + 0)
        let pawns = self.pieces[atk_offset];
        if attacking_side == Side::BLACK {
            attacks |= black_pawn_attacks(pawns);
        } else {
            attacks |= white_pawn_attacks(pawns);
        }

        // 2. Knights (offset + 2)
        let mut knights = self.pieces[atk_offset + 2];
        while knights != 0 {
            attacks |= KNIGHT_ATTACKS[knights.trailing_zeros() as usize];
            knights &= knights - 1;
        }

        // 3. King (offset + 5) — single lookup instead of a while loop since there is always 1 king
        let king_bb = self.pieces[atk_offset + 5];
        debug_assert_ne!(king_bb, 0);
        attacks |= KING_ATTACKS[king_bb.trailing_zeros() as usize];

        // 4. Sliders: Bishops + Queens (offsets +1, +4) and Rooks + Queens (offsets +3, +4)
        let queens = self.pieces[atk_offset + 4];

        let mut bishops = self.pieces[atk_offset + 1] | queens;
        while bishops != 0 {
            attacks |= bishop_attack_paths(bishops.trailing_zeros() as u8, occ);
            bishops &= bishops - 1;
        }

        let mut rooks = self.pieces[atk_offset + 3] | queens;
        while rooks != 0 {
            attacks |= rook_attack_paths(rooks.trailing_zeros() as u8, occ);
            rooks &= rooks - 1;
        }

        attacks
    }
        
    // Used for King Safety 
    pub fn is_square_attacked(&self, sq: usize, attacking_side: Side) -> bool {
        let attacker_idx = attacking_side as usize;
        let defender_idx = 1 - attacker_idx;
        let atk_offset = attacker_idx * 6;
        let occ = self.occupied;

        // 1. Pawns (offset + 0)
        if (PAWN_ATTACKS[defender_idx][sq] & self.pieces[atk_offset]) != 0 {
            return true;
        }

        // 2. Knights (offset + 2) & Kings (offset + 5)
        if (KNIGHT_ATTACKS[sq] & self.pieces[atk_offset + 2]) != 0 {
            return true;
        }
        if (KING_ATTACKS[sq] & self.pieces[atk_offset + 5]) != 0 {
            return true;
        }

        let queens = self.pieces[atk_offset + 4];

        // 3. Diagonal Sliders: Bishops (offset + 1) & Queens (offset + 4)
        let bishops_queens = self.pieces[atk_offset + 1] | queens;
        if (bishop_attack_paths(sq as u8, occ) & bishops_queens) != 0 {
            return true;
        }

        // 4. Orthogonal Sliders: Rooks (offset + 3) & Queens (offset + 4)
        let rooks_queens = self.pieces[atk_offset + 3] | queens;
        (rook_attack_paths(sq as u8, occ) & rooks_queens) != 0
    }

    // Check if current player can capture opponent King
    pub fn is_previous_player_king_in_check(&self) -> bool {
        let opponent_index = self.opponent_player() as usize;
        let opponent_king_sq = self.pieces[opponent_index * 6 + 5].trailing_zeros() as usize;
        self.is_square_attacked(opponent_king_sq, self.active_player)
    }

    // Check if current board is in check
    pub fn is_in_check(&self) -> bool {
        let current_player_index = self.active_player as usize;
        let current_king_sq = self.pieces[current_player_index * 6 + 5].trailing_zeros() as usize;
        self.is_square_attacked(current_king_sq, self.opponent_player())
    }

    // Generate Pseudo-Moves - Only Validate King Safety for Castle / King Movement
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stage_moves(
        &self,
        gen_moves: &mut ArrayVec<ForwardMove, 256>,
        mode: MoveGenMode,
        butterfly_history: &[[[i16; 64]; 64]; 2],
        capture_history: &[[[i16; 13]; 64]; 13],
        cont_1ply: &[[i16; 64]; 13],
        cont_2ply: &[[i16; 64]; 13],
    ) {
        let player_index = self.player_index(self.active_player) & 1;
        let opp_index = self.player_index(self.opponent_player()) & 1;

        // Pass `mode` into your piece generators:
        // - `OnlyTactical`: skips `if mode != MoveGenMode::OnlyTactical` quiet loops
        // - `OnlyQuiets`: skips capture loops!
        king_moves(self, player_index, opp_index, gen_moves, mode, capture_history);
        knight_moves(self, player_index, opp_index, gen_moves, mode, capture_history);
        rook_moves(self, player_index, opp_index, gen_moves, mode, capture_history);
        bishop_moves(self, player_index, opp_index, gen_moves, mode, capture_history);
        queen_moves(self, player_index, opp_index, gen_moves, mode, capture_history);

        match self.active_player {
            Side::WHITE => white_pawn_moves(self, player_index, opp_index, gen_moves, mode, capture_history),
            Side::BLACK => black_pawn_moves(self, player_index, opp_index, gen_moves, mode, capture_history),
            Side::NONE => {}
        }

        // Only score history when generating quiet moves
        if mode != MoveGenMode::OnlyTactical {
            let side_history = &butterfly_history[player_index];

            for m in gen_moves.iter_mut() {
                if m.is_quiet() {
                    let start_sq = (m.start_sq & 63) as usize;
                    let end_sq = (m.end_sq & 63) as usize;
                    let mover = self.mailbox_piece(m.start_sq) as usize;

                    debug_assert!(mover < 13);
                    unsafe {
                        let total = *side_history.get_unchecked(start_sq).get_unchecked(end_sq) as i32
                            + *cont_1ply.get_unchecked(mover).get_unchecked(end_sq) as i32
                            + *cont_2ply.get_unchecked(mover).get_unchecked(end_sq) as i32;

                        m.pv_score = (total >> 2) as i16;
                    }
                }
            }
        }
    }

    pub fn generate_qsearch_moves(
        &self,
        gen_moves: &mut ArrayVec<ForwardMove, 256>,
        mode: MoveGenMode,
        capture_history: &[[[i16; 13]; 64]; 13],
    ) {
        let player_index = self.player_index(self.active_player) & 1;
        let opp_index = self.player_index(self.opponent_player()) & 1;

        king_moves(self, player_index, opp_index, gen_moves, mode, capture_history);
        knight_moves(self, player_index, opp_index, gen_moves, mode, capture_history);
        rook_moves(self, player_index, opp_index, gen_moves, mode, capture_history);
        bishop_moves(self, player_index, opp_index, gen_moves, mode, capture_history);
        queen_moves(self, player_index, opp_index, gen_moves, mode, capture_history);

        match self.active_player {
            Side::WHITE => {
                white_pawn_moves(self, player_index, opp_index, gen_moves, mode, capture_history);
            }
            Side::BLACK => {
                black_pawn_moves(self, player_index, opp_index, gen_moves, mode, capture_history);
            }
            Side::NONE => {}
        }
    }

    pub fn is_pseudo_legal(&self, mv: ForwardMove) -> bool {
        if mv.move_type == MoveFlag::NULL {
            return false;
        }

        let start_sq = mv.start_sq as usize;
        let end_sq = mv.end_sq as usize;
        let capture_sq = mv.capture_sq as usize;
        if start_sq >= 64 || end_sq >= 64 || capture_sq >= 64 || start_sq == end_sq {
            return false;
        }

        let player_idx = self.player_index(self.active_player) & 1;
        let mover = self.mailbox[start_sq];
        if mover == BoardPiece::NONE || piece_player(mover) != player_idx {
            return false; // No friendly piece on start_sq
        }

        let end_bb = 1u64 << end_sq;
        let friendly = self.all_pieces[player_idx];
        if (friendly & end_bb) != 0 {
            return false; // Cannot land on own piece
        }

        let victim = self.mailbox[capture_sq];
        let is_promo = matches!(
            mv.move_type,
            MoveFlag::PROMOTIONQUEEN
                | MoveFlag::PROMOTIONROOK
                | MoveFlag::PROMOTIONBISHOP
                | MoveFlag::PROMOTIONKNIGHT
        );

        // Verify capture square state matches move flag
        match mv.move_type {
            MoveFlag::ENPASSANT => {
                if self.en_passant != mv.end_sq {
                    return false;
                }
                let expected_victim = if self.active_player == Side::WHITE {
                    BoardPiece::BPAWN
                } else {
                    BoardPiece::WPAWN
                };
                if victim != expected_victim || self.mailbox[end_sq] != BoardPiece::NONE {
                    return false;
                }
            }
            MoveFlag::CAPTURE => {
                if capture_sq != end_sq
                    || victim == BoardPiece::NONE
                    || piece_player(victim) == player_idx
                {
                    return false;
                }
            }
            MoveFlag::PROMOTIONQUEEN
            | MoveFlag::PROMOTIONROOK
            | MoveFlag::PROMOTIONBISHOP
            | MoveFlag::PROMOTIONKNIGHT => {
                if capture_sq != end_sq {
                    return false;
                }
                if victim != BoardPiece::NONE && piece_player(victim) == player_idx {
                    return false;
                }
            }
            MoveFlag::MOVE
            | MoveFlag::PAWNOPENMOVE
            | MoveFlag::KINGSIDECASTLE
            | MoveFlag::QUEENSIDECASTLE => {
                if capture_sq != end_sq || victim != BoardPiece::NONE {
                    return false;
                }
            }
            MoveFlag::NULL => return false,
        }

        // Piece-specific movement geometry & path clearance
        match mover {
            BoardPiece::WPAWN => {
                let diff = end_sq as i8 - start_sq as i8;
                let rank = start_sq / 8;
                match mv.move_type {
                    MoveFlag::MOVE => diff == 8 && rank < 6 && victim == BoardPiece::NONE,
                    MoveFlag::PAWNOPENMOVE => {
                        diff == 16
                            && rank == 1
                            && self.mailbox[start_sq + 8] == BoardPiece::NONE
                            && victim == BoardPiece::NONE
                    }
                    MoveFlag::CAPTURE | MoveFlag::ENPASSANT => {
                        rank < 6
                            && ((diff == 7 && (start_sq & 7) != 0)
                                || (diff == 9 && (start_sq & 7) != 7))
                    }
                    MoveFlag::PROMOTIONQUEEN
                    | MoveFlag::PROMOTIONROOK
                    | MoveFlag::PROMOTIONBISHOP
                    | MoveFlag::PROMOTIONKNIGHT => {
                        if rank != 6 {
                            return false;
                        }
                        if victim == BoardPiece::NONE {
                            diff == 8
                        } else {
                            (diff == 7 && (start_sq & 7) != 0)
                                || (diff == 9 && (start_sq & 7) != 7)
                        }
                    }
                    _ => false,
                }
            }
            BoardPiece::BPAWN => {
                let diff = end_sq as i8 - start_sq as i8;
                let rank = start_sq / 8;
                match mv.move_type {
                    MoveFlag::MOVE => diff == -8 && rank > 1 && victim == BoardPiece::NONE,
                    MoveFlag::PAWNOPENMOVE => {
                        diff == -16
                            && rank == 6
                            && self.mailbox[start_sq - 8] == BoardPiece::NONE
                            && victim == BoardPiece::NONE
                    }
                    MoveFlag::CAPTURE | MoveFlag::ENPASSANT => {
                        rank > 1
                            && ((diff == -9 && (start_sq & 7) != 0)
                                || (diff == -7 && (start_sq & 7) != 7))
                    }
                    MoveFlag::PROMOTIONQUEEN
                    | MoveFlag::PROMOTIONROOK
                    | MoveFlag::PROMOTIONBISHOP
                    | MoveFlag::PROMOTIONKNIGHT => {
                        if rank != 1 {
                            return false;
                        }
                        if victim == BoardPiece::NONE {
                            diff == -8
                        } else {
                            (diff == -9 && (start_sq & 7) != 0)
                                || (diff == -7 && (start_sq & 7) != 7)
                        }
                    }
                    _ => false,
                }
            }
            BoardPiece::WKNIGHT | BoardPiece::BKNIGHT => {
                matches!(mv.move_type, MoveFlag::MOVE | MoveFlag::CAPTURE)
                    && !is_promo
                    && (KNIGHT_ATTACKS[start_sq] & end_bb) != 0
            }
            BoardPiece::WBISHOP | BoardPiece::BBISHOP => {
                matches!(mv.move_type, MoveFlag::MOVE | MoveFlag::CAPTURE)
                    && !is_promo
                    && (bishop_attack_paths(mv.start_sq, self.occupied) & end_bb) != 0
            }
            BoardPiece::WROOK | BoardPiece::BROOK => {
                matches!(mv.move_type, MoveFlag::MOVE | MoveFlag::CAPTURE)
                    && !is_promo
                    && (rook_attack_paths(mv.start_sq, self.occupied) & end_bb) != 0
            }
            BoardPiece::WQUEEN | BoardPiece::BQUEEN => {
                matches!(mv.move_type, MoveFlag::MOVE | MoveFlag::CAPTURE)
                    && !is_promo
                    && ((rook_attack_paths(mv.start_sq, self.occupied)
                        | bishop_attack_paths(mv.start_sq, self.occupied))
                        & end_bb)
                        != 0
            }
            BoardPiece::WKING | BoardPiece::BKING => match mv.move_type {
                MoveFlag::KINGSIDECASTLE => {
                    let (expected_start, expected_end, flag, empty, safe) =
                        if self.active_player == Side::WHITE {
                            (4, 6, WHITE_KINGSIDE, WHITE_KINGSIDE_MOVE_PATH, WHITE_KINGSIDE_PATH)
                        } else {
                            (60, 62, BLACK_KINGSIDE, BLACK_KINGSIDE_MOVE_PATH, BLACK_KINGSIDE_PATH)
                        };
                    start_sq == expected_start
                        && end_sq == expected_end
                        && (self.castling_rights & flag) != 0
                        && (empty & self.occupied) == 0
                        && (safe & self.compute_attack_targets(self.opponent_player())) == 0
                }
                MoveFlag::QUEENSIDECASTLE => {
                    let (expected_start, expected_end, flag, empty, safe) =
                        if self.active_player == Side::WHITE {
                            (4, 2, WHITE_QUEENSIDE, WHITE_QUEENSIDE_MOVE_PATH, WHITE_QUEENSIDE_PATH)
                        } else {
                            (60, 58, BLACK_QUEENSIDE, BLACK_QUEENSIDE_MOVE_PATH, BLACK_QUEENSIDE_PATH)
                        };
                    start_sq == expected_start
                        && end_sq == expected_end
                        && (self.castling_rights & flag) != 0
                        && (empty & self.occupied) == 0
                        && (safe & self.compute_attack_targets(self.opponent_player())) == 0
                }
                MoveFlag::MOVE | MoveFlag::CAPTURE => (KING_ATTACKS[start_sq] & end_bb) != 0,
                _ => false,
            },
            BoardPiece::NONE => false,
        }
    }

    // helper method for move piece
    fn _move_piece(&mut self, move_command: ForwardMove) {
        let start_sq = move_command.start_sq as usize;
        let end_sq = move_command.end_sq as usize;
        let move_piece = self.mailbox[start_sq];
        debug_assert!(move_piece != BoardPiece::NONE);

        let piece_type = piece_type_zobrist(move_piece);
        self.zobrist_hash ^= ZOBRIST.pieces[piece_type][start_sq]
                           ^ ZOBRIST.pieces[piece_type][end_sq];

        let player_index = piece_player(move_piece);
        let from_to_bb = (1u64 << start_sq) | (1u64 << end_sq);

        self.pieces[piece_type - 1] ^= from_to_bb;

        self.mailbox[start_sq] = BoardPiece::NONE;
        self.mailbox[end_sq] = move_piece;

        self.all_pieces[player_index] ^= from_to_bb;
        self.occupied ^= from_to_bb;
    }

    // helper method for remove piece
    fn _remove_piece(&mut self, remove_sq: usize) {
        let remove_piece = self.mailbox[remove_sq];
        debug_assert!(remove_piece != BoardPiece::NONE);

        // Update Zobrist
        let remove_piece_type = piece_type_zobrist(remove_piece);
        self.zobrist_hash ^= ZOBRIST.pieces[remove_piece_type][remove_sq];

        let player_index = piece_player(remove_piece);
        let sq_bb = 1u64 << remove_sq;

        // Maps 1..=12 (BoardPiece) to 0..=11
        self.pieces[remove_piece_type - 1] ^= sq_bb;

        self.mailbox[remove_sq] = BoardPiece::NONE;
        self.all_pieces[player_index] ^= sq_bb;
        self.occupied ^= sq_bb;
    }

    fn _place_piece(&mut self, place_sq: usize, piece_type: BoardPiece) {
        debug_assert!(piece_type != BoardPiece::NONE);

        // Update Zobrist
        let add_piece_type = piece_type_zobrist(piece_type);
        self.zobrist_hash ^= ZOBRIST.pieces[add_piece_type][place_sq];

        let player_index = piece_player(piece_type);
        let sq_bb = 1u64 << place_sq;

        // Maps 1..=12 (BoardPiece) to 0..=11
        self.pieces[add_piece_type - 1] ^= sq_bb;

        self.mailbox[place_sq] = piece_type;
        self.all_pieces[player_index] ^= sq_bb;
        self.occupied ^= sq_bb;
    }

    fn get_normalized_king_state(king_sq: u8, is_black: bool) -> (u8, bool) {
        // 1. If it's a black king, swap it to a white "side to move" king via vertical flip
        let k_sq = if is_black { king_sq ^ 56 } else { king_sq };
        
        // 2. Resolve horizontal wing mirroring (Files E-H map to A-D)
        let is_mirrored = (k_sq % 8) >= 4;
        let lookup_sq = if is_mirrored { k_sq ^ 7 } else { k_sq };
        
        (KING_BUCKET_MAP[lookup_sq as usize], is_mirrored)
    }

    pub fn does_move_cross_king_bucket(moved_piece: BoardPiece, forward_move: ForwardMove) -> bool {
        let is_wking = moved_piece == BoardPiece::WKING;
        let is_bking = moved_piece == BoardPiece::BKING;

        (is_wking || is_bking) && {
            let is_black = is_bking;
            let (before_bucket, before_mirror) = Self::get_normalized_king_state(forward_move.start_sq, is_black);
            let (after_bucket, after_mirror) = Self::get_normalized_king_state(forward_move.end_sq, is_black);
            (before_bucket != after_bucket) || (before_mirror != after_mirror)
        }
    }

    pub fn execute_move(&mut self, move_command: ForwardMove) -> BoardPiece {
        let prev_en_passant = self.en_passant;

        // Clear the Previous En Passant
        self.en_passant = 64;

        // Fast early-return for Null Move (avoids corrupting castling_rights via start_sq=0)
        if move_command.move_type == MoveFlag::NULL {
            self.active_player = self.opponent_player();
            self.zobrist_hash ^= ZOBRIST.en_passant[prev_en_passant as usize]
                ^ ZOBRIST.side_to_move;
                
            return BoardPiece::NONE;
        }

        let prev_castling = self.castling_rights;

        // Remove the Capture Square
        let remove_piece = self.mailbox[move_command.capture_sq as usize];

        // Branchless Castling Rights Update (two L1 byte lookups, zero jump tables)
        self.castling_rights &= CASTLING_SPOILERS[move_command.start_sq as usize]
            & CASTLING_SPOILERS[move_command.end_sq as usize];

        match move_command.move_type {
            MoveFlag::MOVE => {
                self._move_piece(move_command);
            },
            MoveFlag::PAWNOPENMOVE => {
                // Update En Passant
                match self.active_player {
                    Side::WHITE => {
                        self.en_passant = move_command.start_sq + 8;
                    },
                    Side::BLACK => {
                        self.en_passant = move_command.start_sq - 8;
                    },
                    Side::NONE => {},
                }
            
                self._move_piece(move_command);
            },
            MoveFlag::KINGSIDECASTLE => {
                match self.active_player {
                    Side::WHITE => {
                        let king_move_cmd = ForwardMove { 
                            start_sq: 4, end_sq: 6, capture_sq: 6, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(king_move_cmd);

                        let rook_move_cmd = ForwardMove { 
                            start_sq: 7, end_sq: 5, capture_sq: 5, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(rook_move_cmd);
                    },
                    Side::BLACK => {
                        let king_move_cmd = ForwardMove { 
                            start_sq: 60, end_sq: 62, capture_sq: 62, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(king_move_cmd);

                        let rook_move_cmd = ForwardMove { 
                            start_sq: 63, end_sq: 61, capture_sq: 61, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(rook_move_cmd);
                    },
                    Side::NONE => {},
                }
            },
            MoveFlag::QUEENSIDECASTLE => {
                match self.active_player {
                    Side::WHITE => {
                        let king_move_cmd = ForwardMove { 
                            start_sq: 4, end_sq: 2, capture_sq: 2, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(king_move_cmd);

                        let rook_move_cmd = ForwardMove { 
                            start_sq: 0, end_sq: 3, capture_sq: 3, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(rook_move_cmd);
                    },
                    Side::BLACK => {
                        let king_move_cmd = ForwardMove { 
                            start_sq: 60, end_sq: 58, capture_sq: 58, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(king_move_cmd);

                        let rook_move_cmd = ForwardMove { 
                            start_sq: 56, end_sq: 59, capture_sq: 59, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(rook_move_cmd);
                    },
                    Side::NONE => {},
                }
            },
            MoveFlag::PROMOTIONQUEEN | MoveFlag::PROMOTIONROOK |
            MoveFlag::PROMOTIONBISHOP | MoveFlag::PROMOTIONKNIGHT => {
                self._remove_piece(move_command.start_sq as usize);
                if remove_piece != BoardPiece::NONE {
                    self._remove_piece(move_command.capture_sq as usize);
                }

                match self.active_player {
                    Side::WHITE => {
                        self._place_piece(move_command.end_sq as usize, 
                            white_promotion_piece(move_command.move_type)
                        );
                    },
                    Side::BLACK => {
                        self._place_piece(move_command.end_sq as usize, 
                            black_promotion_piece(move_command.move_type)
                        );
                    },
                    Side::NONE => {},
                }
            },
            MoveFlag::CAPTURE | MoveFlag::ENPASSANT => {
                self._remove_piece(move_command.capture_sq as usize);
                self._move_piece(move_command);
            },
            MoveFlag::NULL => {},
        }

        self.active_player = self.opponent_player();

        // Completely branchless Zobrist update for Castling, En Passant, and Side to Move
        self.zobrist_hash ^= ZOBRIST.castling[prev_castling as usize]
            ^ ZOBRIST.castling[self.castling_rights as usize]
            ^ ZOBRIST.en_passant[prev_en_passant as usize]
            ^ ZOBRIST.en_passant[self.en_passant as usize]
            ^ ZOBRIST.side_to_move;

        debug_assert_eq!(
            self.zobrist_hash,
            self.compute_zobrist_from_scratch(),
            "Zobrist desync after move {:?}!",
            move_command
        );

        remove_piece
    }

    // Undo Move
    pub fn unexecute_move(&mut self, undo_move_cmd: UndoMove) {
        // Swap Active
        self.active_player = self.opponent_player();
        
        // Undo Move
        match undo_move_cmd.move_type() {
            MoveFlag::MOVE | MoveFlag::PAWNOPENMOVE => {
                let undo_command = ForwardMove {
                    start_sq: undo_move_cmd.end_sq,
                    end_sq: undo_move_cmd.start_sq,
                    capture_sq: undo_move_cmd.start_sq,
                    move_type: MoveFlag::MOVE,
                    pv_score: 0,
                };
                self._move_piece(undo_command);
            }
            MoveFlag::CAPTURE | MoveFlag::ENPASSANT => {
                let undo_command = ForwardMove {
                    start_sq: undo_move_cmd.end_sq,
                    end_sq: undo_move_cmd.start_sq,
                    capture_sq: undo_move_cmd.start_sq,
                    move_type: MoveFlag::MOVE,
                    pv_score: 0,
                };
                self._move_piece(undo_command);
                // Guaranteed non-empty capture: zero `if` check needed
                self._place_piece(
                    undo_move_cmd.capture_sq as usize, 
                    undo_move_cmd.captured_piece(),
                );
            }
            MoveFlag::KINGSIDECASTLE => match self.active_player {
                Side::WHITE => {
                    self._move_piece(ForwardMove {
                        start_sq: 6,
                        end_sq: 4,
                        capture_sq: 4,
                        move_type: MoveFlag::MOVE,
                        pv_score: 0,
                    });
                    self._move_piece(ForwardMove {
                        start_sq: 5,
                        end_sq: 7,
                        capture_sq: 7,
                        move_type: MoveFlag::MOVE,
                        pv_score: 0,
                    });
                }
                Side::BLACK => {
                    self._move_piece(ForwardMove {
                        start_sq: 62,
                        end_sq: 60,
                        capture_sq: 60,
                        move_type: MoveFlag::MOVE,
                        pv_score: 0,
                    });
                    self._move_piece(ForwardMove {
                        start_sq: 61,
                        end_sq: 63,
                        capture_sq: 63,
                        move_type: MoveFlag::MOVE,
                        pv_score: 0,
                    });
                }
                Side::NONE => {}
            },
            MoveFlag::QUEENSIDECASTLE => match self.active_player {
                Side::WHITE => {
                    self._move_piece(ForwardMove {
                        start_sq: 2,
                        end_sq: 4,
                        capture_sq: 4,
                        move_type: MoveFlag::MOVE,
                        pv_score: 0,
                    });
                    self._move_piece(ForwardMove {
                        start_sq: 3,
                        end_sq: 0,
                        capture_sq: 0,
                        move_type: MoveFlag::MOVE,
                        pv_score: 0,
                    });
                }
                Side::BLACK => {
                    self._move_piece(ForwardMove {
                        start_sq: 58,
                        end_sq: 60,
                        capture_sq: 60,
                        move_type: MoveFlag::MOVE,
                        pv_score: 0,
                    });
                    self._move_piece(ForwardMove {
                        start_sq: 59,
                        end_sq: 56,
                        capture_sq: 56,
                        move_type: MoveFlag::MOVE,
                        pv_score: 0,
                    });
                }
                Side::NONE => {}
            },
            MoveFlag::PROMOTIONQUEEN | MoveFlag::PROMOTIONROOK | 
            MoveFlag::PROMOTIONBISHOP | MoveFlag::PROMOTIONKNIGHT => {
                self._remove_piece(undo_move_cmd.end_sq as usize);

                match self.active_player {
                    Side::WHITE => {
                        self._place_piece(undo_move_cmd.start_sq as usize, BoardPiece::WPAWN);
                    },
                    Side::BLACK => {
                        self._place_piece(undo_move_cmd.start_sq as usize, BoardPiece::BPAWN);
                    },
                    Side::NONE => {},
                }

                let captured = undo_move_cmd.captured_piece();
                if captured != BoardPiece::NONE {
                    self._place_piece(undo_move_cmd.capture_sq as usize, captured);
                }
            },
            MoveFlag::NULL => {},
        }

        // Restore En Passant
        self.en_passant = undo_move_cmd.prev_en_passant;
        self.castling_rights = undo_move_cmd.prev_castle_rights;

        // Restore exact Zobrist hash directly (zero Zobrist table lookups on undo)
        self.zobrist_hash = undo_move_cmd.prev_zobrist_hash;

        debug_assert_eq!(
            self.zobrist_hash,
            self.compute_zobrist_from_scratch(),
            "Zobrist desync after move {:?}!",
            undo_move_cmd
        );
    }

    #[cfg(debug_assertions)]
    pub fn debug_verify_accumulator(&mut self, accumulators: &mut AccumulatorHistory) {
        let ply = self.ply;

        // 1. Snapshot the incremental/backfilled white & black accumulators
        let expected_white = accumulators.moves[ply].white;
        let expected_black = accumulators.moves[ply].black;

        // 2. Recompute ground-truth accumulator from scratch into `accumulators.moves[ply]`
        self.create_accumulator_from_scratch(accumulators);

        // 3. Assert bit-exact parity across all 256 neurons for both perspectives
        debug_assert_eq!(
            expected_white,
            accumulators.moves[ply].white,
            "White NNUE accumulator desynced at ply {}!",
            ply,
        );

        debug_assert_eq!(
            expected_black,
            accumulators.moves[ply].black,
            "Black NNUE accumulator desynced at ply {}!",
            ply,
        );
    }

    fn accumulate_features(
        weights: &[[i16; HIDDEN_SIZE]; NUM_FEATURES],
        indices: &[usize],
        target: &mut [i16; HIDDEN_SIZE],
    ) {
        target.fill(0);

        for &feat_idx in indices {
            debug_assert!(feat_idx < NUM_FEATURES);
            // SAFETY: `get_feature_index` and `CASTLING_BASE + offset` stay within `0..NUM_FEATURES`.
            let row = unsafe { weights.get_unchecked(feat_idx) };

            for i in 0..HIDDEN_SIZE {
                target[i] = target[i].wrapping_add(row[i]);
            }
        }
    }

    /// Recomputes ONLY the White perspective accumulator from scratch into `accumulators.moves[self.ply].white`.
    pub fn refresh_white_accumulator(&self, accumulators: &mut AccumulatorHistory) {
        let w_king_bb = self.pieces[5];
        let w_king_sq = w_king_bb.trailing_zeros() as u8;

        let white_occupied = self.all_pieces[Side::WHITE as usize];
        let black_occupied = self.all_pieces[Side::BLACK as usize];
        let mut pieces_bb = (white_occupied & !w_king_bb) | black_occupied;

        let mut indices = [0usize; 35];
        let mut count = 0;

        while pieces_bb != 0 {
            let sq = pieces_bb.trailing_zeros() as u8;
            let piece = self.mailbox[(sq & 63) as usize];

            debug_assert!(count < 35);
            indices[count] = get_feature_index(w_king_sq, piece, sq, false);
            count += 1;

            pieces_bb &= pieces_bb - 1;
        }

        // Add global castling rights (White perspective: [wK, wQ, bK, bQ] mirrored by mirror_w)
        let raw_rights = self.castling_rights & 0x0F;
        let mirror_w = ((w_king_sq & 7) >= 4) as u8;
        let diff = ((raw_rights ^ (raw_rights >> 1)) & 0b0101) * mirror_w;
        let mut w_rights = raw_rights ^ (diff | (diff << 1));

        while w_rights != 0 && count < 35 {
            let offset = w_rights.trailing_zeros() as usize;
            indices[count] = CASTLING_BASE + offset;
            count += 1;
            w_rights &= w_rights - 1;
        }

        let target_white = &mut accumulators.moves[self.ply].white;
        Self::accumulate_features(&self.nnue_network.l1_weights, &indices[..count], target_white);
    }

    /// Recomputes ONLY the Black perspective accumulator from scratch into `accumulators.moves[self.ply].black`.
    pub fn refresh_black_accumulator(&self, accumulators: &mut AccumulatorHistory) {
        let b_king_bb = self.pieces[11];
        let b_king_sq = b_king_bb.trailing_zeros() as u8;

        let white_occupied = self.all_pieces[Side::WHITE as usize];
        let black_occupied = self.all_pieces[Side::BLACK as usize];
        let mut pieces_bb = (black_occupied & !b_king_bb) | white_occupied;

        let mut indices = [0usize; 35];
        let mut count = 0;

        while pieces_bb != 0 {
            let sq = pieces_bb.trailing_zeros() as u8;
            let piece = self.mailbox[(sq & 63) as usize];

            debug_assert!(count < 35);
            indices[count] = get_feature_index(b_king_sq, piece, sq, true);
            count += 1;

            pieces_bb &= pieces_bb - 1;
        }

        // Add global castling rights (Black perspective: [bK, bQ, wK, wQ] mirrored by mirror_b)
        let raw_rights = self.castling_rights & 0x0F;
        let mirror_b = (((b_king_sq ^ 56) & 7) >= 4) as u8;
        let b_base_rights = ((raw_rights >> 2) | (raw_rights << 2)) & 0x0F;
        let diff = ((b_base_rights ^ (b_base_rights >> 1)) & 0b0101) * mirror_b;
        let mut b_rights = b_base_rights ^ (diff | (diff << 1));

        while b_rights != 0 && count < 35 {
            let offset = b_rights.trailing_zeros() as usize;
            indices[count] = CASTLING_BASE + offset;
            count += 1;
            b_rights &= b_rights - 1;
        }

        let target_black = &mut accumulators.moves[self.ply].black;
        Self::accumulate_features(&self.nnue_network.l1_weights, &indices[..count], target_black);
    }

    // Initializes both perspectives at the root position (`self.ply == 0`).
    pub fn create_accumulator_from_scratch(&self, accumulators: &mut AccumulatorHistory) {
        self.refresh_white_accumulator(accumulators);
        self.refresh_black_accumulator(accumulators);
    }

    pub fn evaluate(
        &mut self, 
        accumulators: &mut AccumulatorHistory, 
        buffer: &mut NnueInferenceBuffer,
        history: &mut [UndoMove],
    ) -> i16 {
        let ply = self.ply;

        // --- TRUE LAZY BACKFILL: Materialize White & Black accumulators independently ---
        if ply > 0 {
            let latest = history[ply - 1].acc_state;

            // 1. Materialize White Perspective if not yet Clean/Computed
            if latest.white() != AccState::Clean {
                let mut curr = ply - 1;
                while curr > 0
                    && history[curr - 1].acc_state.white() != AccState::Clean
                    && history[curr].acc_state.white() != AccState::NeedsRefresh
                {
                    curr -= 1;
                }

                if history[curr].acc_state.white() == AccState::NeedsRefresh {
                    // White king crossed a bucket/mirror line: refresh White perspective directly at `ply`
                    self.refresh_white_accumulator(accumulators);
                    history[ply - 1].acc_state = history[ply - 1].acc_state.with_white(AccState::Clean);
                } else {
                    // Step forward from `curr..ply`, applying pending incremental deltas to White only
                    for step in curr..ply {
                        let undo = history[step];
                        if undo.move_type() == MoveFlag::NULL {
                            accumulators.moves[step + 1].white = accumulators.moves[step].white;
                        } else {
                            self.apply_white_incremental_delta(accumulators, step, undo);
                        }
                        history[step].acc_state = history[step].acc_state.with_white(AccState::Clean);
                    }
                }
            }

            // 2. Materialize Black Perspective if not yet Clean/Computed
            if latest.black() != AccState::Clean {
                let mut curr = ply - 1;
                while curr > 0
                    && history[curr - 1].acc_state.black() != AccState::Clean
                    && history[curr].acc_state.black() != AccState::NeedsRefresh
                {
                    curr -= 1;
                }

                if history[curr].acc_state.black() == AccState::NeedsRefresh {
                    // Black king crossed a bucket/mirror line: refresh Black perspective directly at `ply`
                    self.refresh_black_accumulator(accumulators);
                    history[ply - 1].acc_state = history[ply - 1].acc_state.with_black(AccState::Clean);
                } else {
                    // Step forward from `curr..ply`, applying pending incremental deltas to Black only
                    for step in curr..ply {
                        let undo = history[step];
                        if undo.move_type() == MoveFlag::NULL {
                            accumulators.moves[step + 1].black = accumulators.moves[step].black;
                        } else {
                            self.apply_black_incremental_delta(accumulators, step, undo);
                        }
                        history[step].acc_state = history[step].acc_state.with_black(AccState::Clean);
                    }
                }
            }
        }

        // --- DEBUG PARITY CHECK (Erased completely in `--release` builds!) ---
        #[cfg(debug_assertions)]
        self.debug_verify_accumulator(accumulators);

        // --- PERSPECTIVE ROUTING ---
        let (active_acc, opp_acc) = match self.active_player {
            Side::WHITE => (&accumulators.moves[self.ply].white, &accumulators.moves[self.ply].black),
            Side::BLACK => (&accumulators.moves[self.ply].black, &accumulators.moves[self.ply].white),
            Side::NONE => panic!("Invalid Game State: active_player cannot be Side::NONE during NNUE accumulator fetching!"),
        };

        // --- SINGLE-STAGE BUCKETED FORWARD PASS (NEON / AVX2 / Scalar) ---
        // Selects bucket `0..=7` via `self.occupied.count_ones()`, computes the fused
        // CReLU/SCReLU dot product across all 2048 neurons, and returns centipawns (`>> 10`).
        self.nnue_network
            .evaluate_forward(active_acc, opp_acc, self.occupied)
    }

    /// Incrementally advances ONLY the White perspective accumulator from `step` to `step + 1`.
    pub fn apply_white_incremental_delta(
        &self,
        accumulators: &mut AccumulatorHistory,
        step: usize,
        undo: UndoMove,
    ) {
        let move_piece = undo.moved_piece;
        let move_type = undo.move_type();
        let captured_piece = undo.captured_piece();
        let moving_side = piece_player(move_piece) & 1;

        let w_king_sq = if move_piece == BoardPiece::WKING {
            undo.end_sq
        } else {
            self.pieces[5].trailing_zeros() as u8
        };

        let added_piece = match move_type {
            MoveFlag::PROMOTIONQUEEN  => [BoardPiece::WQUEEN,  BoardPiece::BQUEEN][moving_side],
            MoveFlag::PROMOTIONROOK   => [BoardPiece::WROOK,   BoardPiece::BROOK][moving_side],
            MoveFlag::PROMOTIONBISHOP => [BoardPiece::WBISHOP, BoardPiece::BBISHOP][moving_side],
            MoveFlag::PROMOTIONKNIGHT => [BoardPiece::WKNIGHT, BoardPiece::BKNIGHT][moving_side],
            _ => move_piece,
        };

        let (left, right) = accumulators.moves.split_at_mut(step + 1);
        let prev_white = &left[step].white;
        let curr_white = &mut right[0].white;
        let weights = &self.nnue_network.l1_weights;

        // 1. Fused Copy + Moving Piece + Capture Delta (1024 i16 neurons -> auto-vectorized NEON/AVX2)
        if move_piece == BoardPiece::WKING {
            curr_white.copy_from_slice(prev_white);
        } else {
            let w_rem = &weights[get_feature_index(w_king_sq, move_piece, undo.start_sq, false)];
            let w_add = &weights[get_feature_index(w_king_sq, added_piece, undo.end_sq, false)];

            if captured_piece != BoardPiece::NONE {
                let w_cap = &weights[get_feature_index(w_king_sq, captured_piece, undo.capture_sq, false)];
                for i in 0..HIDDEN_SIZE {
                    curr_white[i] = prev_white[i]
                        .wrapping_add(w_add[i])
                        .wrapping_sub(w_rem[i])
                        .wrapping_sub(w_cap[i]);
                }
            } else {
                for i in 0..HIDDEN_SIZE {
                    curr_white[i] = prev_white[i].wrapping_add(w_add[i]).wrapping_sub(w_rem[i]);
                }
            }
        }

        // 2. Castling Rook Delta
        if move_type == MoveFlag::KINGSIDECASTLE || move_type == MoveFlag::QUEENSIDECASTLE {
            let (rook_piece, rook_from, rook_to) = match (moving_side, move_type) {
                (0, MoveFlag::KINGSIDECASTLE)  => (BoardPiece::WROOK, undo.start_sq + 3, undo.start_sq + 1),
                (0, MoveFlag::QUEENSIDECASTLE) => (BoardPiece::WROOK, undo.start_sq - 4, undo.start_sq - 1),
                (1, MoveFlag::KINGSIDECASTLE)  => (BoardPiece::BROOK, undo.start_sq + 3, undo.start_sq + 1),
                (1, MoveFlag::QUEENSIDECASTLE) => (BoardPiece::BROOK, undo.start_sq - 4, undo.start_sq - 1),
                _ => unreachable!(),
            };

            let w_r_rem = &weights[get_feature_index(w_king_sq, rook_piece, rook_from, false)];
            let w_r_add = &weights[get_feature_index(w_king_sq, rook_piece, rook_to, false)];

            for i in 0..HIDDEN_SIZE {
                curr_white[i] = curr_white[i].wrapping_add(w_r_add[i]).wrapping_sub(w_r_rem[i]);
            }
        }

        // 3. Subtract lost castling-right features (White perspective)
        let post_castle_rights = undo.prev_castle_rights
            & CASTLING_SPOILERS[undo.start_sq as usize]
            & CASTLING_SPOILERS[undo.end_sq as usize];
        let raw_lost = (undo.prev_castle_rights & !post_castle_rights) & 0x0F;

        if raw_lost != 0 {
            let mirror_w = ((w_king_sq & 7) >= 4) as u8;
            let diff = ((raw_lost ^ (raw_lost >> 1)) & 0b0101) * mirror_w;
            let mut w_lost = raw_lost ^ (diff | (diff << 1));

            while w_lost != 0 {
                let row = &weights[CASTLING_BASE + (w_lost.trailing_zeros() as usize)];
                for i in 0..HIDDEN_SIZE {
                    curr_white[i] = curr_white[i].wrapping_sub(row[i]);
                }
                w_lost &= w_lost - 1;
            }
        }
    }

    /// Incrementally advances ONLY the Black perspective accumulator from `step` to `step + 1`.
    pub fn apply_black_incremental_delta(
        &self,
        accumulators: &mut AccumulatorHistory,
        step: usize,
        undo: UndoMove,
    ) {
        let move_piece = undo.moved_piece;
        let move_type = undo.move_type();
        let captured_piece = undo.captured_piece();
        let moving_side = piece_player(move_piece) & 1;

        let b_king_sq = if move_piece == BoardPiece::BKING {
            undo.end_sq
        } else {
            self.pieces[11].trailing_zeros() as u8
        };

        let added_piece = match move_type {
            MoveFlag::PROMOTIONQUEEN  => [BoardPiece::WQUEEN,  BoardPiece::BQUEEN][moving_side],
            MoveFlag::PROMOTIONROOK   => [BoardPiece::WROOK,   BoardPiece::BROOK][moving_side],
            MoveFlag::PROMOTIONBISHOP => [BoardPiece::WBISHOP, BoardPiece::BBISHOP][moving_side],
            MoveFlag::PROMOTIONKNIGHT => [BoardPiece::WKNIGHT, BoardPiece::BKNIGHT][moving_side],
            _ => move_piece,
        };

        let (left, right) = accumulators.moves.split_at_mut(step + 1);
        let prev_black = &left[step].black;
        let curr_black = &mut right[0].black;
        let weights = &self.nnue_network.l1_weights;

        // 1. Fused Copy + Moving Piece + Capture Delta
        if move_piece == BoardPiece::BKING {
            curr_black.copy_from_slice(prev_black);
        } else {
            let b_rem = &weights[get_feature_index(b_king_sq, move_piece, undo.start_sq, true)];
            let b_add = &weights[get_feature_index(b_king_sq, added_piece, undo.end_sq, true)];

            if captured_piece != BoardPiece::NONE {
                let b_cap = &weights[get_feature_index(b_king_sq, captured_piece, undo.capture_sq, true)];
                for i in 0..HIDDEN_SIZE {
                    curr_black[i] = prev_black[i]
                        .wrapping_add(b_add[i])
                        .wrapping_sub(b_rem[i])
                        .wrapping_sub(b_cap[i]);
                }
            } else {
                for i in 0..HIDDEN_SIZE {
                    curr_black[i] = prev_black[i].wrapping_add(b_add[i]).wrapping_sub(b_rem[i]);
                }
            }
        }

        // 2. Castling Rook Delta
        if move_type == MoveFlag::KINGSIDECASTLE || move_type == MoveFlag::QUEENSIDECASTLE {
            let (rook_piece, rook_from, rook_to) = match (moving_side, move_type) {
                (0, MoveFlag::KINGSIDECASTLE)  => (BoardPiece::WROOK, undo.start_sq + 3, undo.start_sq + 1),
                (0, MoveFlag::QUEENSIDECASTLE) => (BoardPiece::WROOK, undo.start_sq - 4, undo.start_sq - 1),
                (1, MoveFlag::KINGSIDECASTLE)  => (BoardPiece::BROOK, undo.start_sq + 3, undo.start_sq + 1),
                (1, MoveFlag::QUEENSIDECASTLE) => (BoardPiece::BROOK, undo.start_sq - 4, undo.start_sq - 1),
                _ => unreachable!(),
            };

            let b_r_rem = &weights[get_feature_index(b_king_sq, rook_piece, rook_from, true)];
            let b_r_add = &weights[get_feature_index(b_king_sq, rook_piece, rook_to, true)];

            for i in 0..HIDDEN_SIZE {
                curr_black[i] = curr_black[i].wrapping_add(b_r_add[i]).wrapping_sub(b_r_rem[i]);
            }
        }

        // 3. Subtract lost castling-right features (Black perspective)
        let post_castle_rights = undo.prev_castle_rights
            & CASTLING_SPOILERS[undo.start_sq as usize]
            & CASTLING_SPOILERS[undo.end_sq as usize];
        let raw_lost = (undo.prev_castle_rights & !post_castle_rights) & 0x0F;

        if raw_lost != 0 {
            let mirror_b = (((b_king_sq ^ 56) & 7) >= 4) as u8;
            let b_base_lost = ((raw_lost >> 2) | (raw_lost << 2)) & 0x0F;
            let diff = ((b_base_lost ^ (b_base_lost >> 1)) & 0b0101) * mirror_b;
            let mut b_lost = b_base_lost ^ (diff | (diff << 1));

            while b_lost != 0 {
                let row = &weights[CASTLING_BASE + (b_lost.trailing_zeros() as usize)];
                for i in 0..HIDDEN_SIZE {
                    curr_black[i] = curr_black[i].wrapping_sub(row[i]);
                }
                b_lost &= b_lost - 1;
            }
        }
    }

    pub fn has_non_pawn_material_for_active_side(&self) -> bool {
        let offset = (self.active_player as usize) * 6;
        (self.pieces[offset + 1]
            | self.pieces[offset + 2]
            | self.pieces[offset + 3]
            | self.pieces[offset + 4]) != 0
    }

    pub fn increment_ply(&mut self) {
        self.ply += 1;
    }

    pub fn decrement_ply(&mut self) {
        self.ply -= 1;
    }    

    /// Pulls the least valuable piece out of the attacker pool for `stm` (0 = White, 1 = Black).
    /// Lightweight version for move ordering: skips pin masks and king check-legality simulations.
    pub fn get_least_valuable_attacker(&self, attackers_pool: u64, stm: usize) -> (u8, BoardPiece) {
        // Ordered from least valuable to most valuable: Pawn, Knight, Bishop, Rook, Queen, King
        const SEARCH_ORDER: [[(usize, BoardPiece); 6]; 2] = [
            [
                (0, BoardPiece::WPAWN),
                (2, BoardPiece::WKNIGHT),
                (1, BoardPiece::WBISHOP),
                (3, BoardPiece::WROOK),
                (4, BoardPiece::WQUEEN),
                (5, BoardPiece::WKING),
            ],
            [
                (6, BoardPiece::BPAWN),
                (8, BoardPiece::BKNIGHT),
                (7, BoardPiece::BBISHOP),
                (9, BoardPiece::BROOK),
                (10, BoardPiece::BQUEEN),
                (11, BoardPiece::BKING),
            ],
        ];

        let pool = attackers_pool & self.all_pieces[stm];
        if pool == 0 {
            return (0, BoardPiece::NONE);
        }

        for &(piece_idx, board_piece) in &SEARCH_ORDER[stm] {
            let subset = pool & self.pieces[piece_idx];
            if subset != 0 {
                return (subset.trailing_zeros() as u8, board_piece);
            }
        }

        (0, BoardPiece::NONE)
    }

    /// Aggregates non-sliding attackers targeting a square using your native function hooks.
    pub fn get_leaper_attacks_to(&self, target_sq: u8) -> u64 {
        let target_bb = 1u64 << target_sq;
        let sq = target_sq as usize;

        // Knights (W=2, B=8) & Kings (W=5, B=11)
        let mut leapers = KNIGHT_ATTACKS[sq] & (self.pieces[2] | self.pieces[8]);
        leapers |= KING_ATTACKS[sq] & (self.pieces[5] | self.pieces[11]);

        // White Pawns (index 0) attacking target_sq (located south-west/south-east of target)
        let white_pawn_attackers = ((target_bb >> 9) & NOT_H_FILE) | ((target_bb >> 7) & NOT_A_FILE);
        leapers |= white_pawn_attackers & self.pieces[0];

        // Black Pawns (index 6) attacking target_sq (located north-west/north-east of target)
        let black_pawn_attackers = ((target_bb << 7) & NOT_H_FILE) | ((target_bb << 9) & NOT_A_FILE);
        leapers |= black_pawn_attackers & self.pieces[6];

        leapers
    }

    /// Generates sliding attacks on the fly using your engine's ray paths.
    fn get_slider_attackers(&self, target_sq: u8, occupied: u64) -> u64 {
        // Queens: White (4), Black (10)
        let queens = self.pieces[4] | self.pieces[10];

        // Bishops: White (1), Black (7) | Rooks: White (3), Black (9)
        (bishop_attack_paths(target_sq, occupied) & (self.pieces[1] | self.pieces[7] | queens))
        | (rook_attack_paths(target_sq, occupied) & (self.pieces[3] | self.pieces[9] | queens))
    }

    /// Stockfish-style threshold SEE for pure captures and en passant moves.
    /// Aborts immediately as soon as the net exchange is guaranteed to be >= `threshold` or < `threshold`.
    pub fn see_ge(&self, m: ForwardMove, threshold: i16) -> bool {
        let victim_val = piece_value(self.mailbox_piece(m.capture_sq));

        // 1. Immediate fail-low: even winning the victim for free doesn't reach threshold
        let mut swap_value = victim_val - threshold;
        if swap_value < 0 {
            return false;
        }

        // 2. Immediate fail-high: even losing our piece for free still meets threshold
        swap_value = piece_value(self.mailbox_piece(m.start_sq)) - swap_value;
        if swap_value <= 0 {
            return true;
        }

        // 3. Initial State Sandbox (handles both standard captures and en passant identically)
        let from_bb = 1u64 << m.start_sq;
        let target_bb = 1u64 << m.end_sq;
        let capture_bb = 1u64 << m.capture_sq;

        let mut live_pieces = (self.all_pieces[0] | self.all_pieces[1]) & !from_bb & !capture_bb;
        let mut occupancy = live_pieces | target_bb;

        let kings_attacking = KING_ATTACKS[m.end_sq as usize] & (self.pieces[5] | self.pieces[11]);
        let mut attackers_pool = (self.get_leaper_attacks_to(m.end_sq)
            | kings_attacking
            | self.get_slider_attackers(m.end_sq, occupancy))
            & live_pieces;

        let mut stm = self.active_player as usize;
        let mut result: i16 = 1;

        // 4. Early-Exit Recapture Simulation Loop (Zero-window Negamax around `threshold`)
        loop {
            stm ^= 1;
            attackers_pool &= live_pieces;

            let (attacker_sq, attacker_piece) = self.get_least_valuable_attacker(attackers_pool, stm);
            if attacker_piece == BoardPiece::NONE {
                break;
            }

            // King-legality guard: King only captures if opponent has zero defenders left
            if matches!(attacker_piece, BoardPiece::WKING | BoardPiece::BKING) {
                if (attackers_pool & self.all_pieces[stm ^ 1]) == 0 {
                    result ^= 1;
                }
                break;
            }

            result ^= 1;
            swap_value = piece_value(attacker_piece) - swap_value;

            // Zero-window stand-pat cutoff: current capturer can stop now and beat the bound
            if swap_value < result {
                break;
            }

            let attacker_bb = 1u64 << attacker_sq;
            live_pieces ^= attacker_bb;
            occupancy ^= attacker_bb;

            attackers_pool |= self.get_slider_attackers(m.end_sq, occupancy);
        }

        result != 0
    }
}
