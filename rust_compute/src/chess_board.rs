use crate::bishop_mask::*;
use crate::king_mask::*;
use crate::knight_mask::*;
use crate::pawn_mask::*;
use crate::rook_mask::*;
use crate::queen_mask::*;
use crate::move_command::*;
use crate::zobrist_hash::*;
use crate::nnue_network::*;
use crate::board_accumlator::*;
use arrayvec::ArrayVec;

// 0 -> White / 1 -> Black
#[cfg_attr(target_arch = "aarch64", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(64)))]
#[derive(Debug, Clone)] 
pub struct ChessBoard {
    pub pawns: [u64; 2],
    pub knights: [u64; 2],
    pub bishops: [u64; 2],
    pub rooks: [u64; 2],
    pub queens: [u64; 2],
    pub kings: [u64; 2],
    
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
            pawns: [0, 0],
            knights: [0, 0],
            bishops: [0, 0],
            rooks: [0, 0],
            queens: [0, 0],
            kings: [0, 0],
            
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
        for color in 0..2 {
            // Ranks: White = 0 & 1, Black = 6 & 7
            let piece_rank_offset = if color == 0 { 0 } else { 56 };
            let pawn_rank_offset  = if color == 0 { 8 } else { 48 };

            // 1. Initialize Pawns
            for i in 0..8 {
                let sq = pawn_rank_offset + i;
                self.pawns[color] |= 1u64 << sq;
                self.mailbox[sq] = if color == 0 { BoardPiece::WPAWN } else { BoardPiece::BPAWN };
            }

            // 2. Initialize Major Pieces (Bitboards)
            self.rooks[color]   |= (1u64 << piece_rank_offset) | (1u64 << (piece_rank_offset + 7));
            self.knights[color] |= (1u64 << (piece_rank_offset + 1)) | (1u64 << (piece_rank_offset + 6));
            self.bishops[color] |= (1u64 << (piece_rank_offset + 2)) | (1u64 << (piece_rank_offset + 5));
            self.queens[color]  |= 1u64 << (piece_rank_offset + 3);
            self.kings[color]   |= 1u64 << (piece_rank_offset + 4);

            // 3. Initialize Major Pieces (Mailbox)
            let pieces = if color == 0 {
                [BoardPiece::WROOK, BoardPiece::WKNIGHT, BoardPiece::WBISHOP, BoardPiece::WQUEEN, 
                BoardPiece::WKING, BoardPiece::WBISHOP, BoardPiece::WKNIGHT, BoardPiece::WROOK]
            } else {
                [BoardPiece::BROOK, BoardPiece::BKNIGHT, BoardPiece::BBISHOP, BoardPiece::BQUEEN, 
                BoardPiece::BKING, BoardPiece::BBISHOP, BoardPiece::BKNIGHT, BoardPiece::BROOK]
            };

            self.mailbox[piece_rank_offset..8 + piece_rank_offset].copy_from_slice(&pieces);

            // 4. Composite Bitboards
            self.all_pieces[color] = self.pawns[color] | self.rooks[color] | 
                                    self.knights[color] | self.bishops[color] | 
                                    self.queens[color] | self.kings[color];
            self.occupied |= self.all_pieces[color];

            // 5. Compute Zobrist
            self.zobrist_hash = self.compute_zobrist_from_scratch();
        }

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
        self.pawns = [0; 2];
        self.knights = [0; 2];
        self.bishops = [0; 2];
        self.rooks = [0; 2];
        self.queens = [0; 2];
        self.kings = [0; 2];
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
                    'P' => { self.pawns[0] |= bit; BoardPiece::WPAWN }
                    'N' => { self.knights[0] |= bit; BoardPiece::WKNIGHT }
                    'B' => { self.bishops[0] |= bit; BoardPiece::WBISHOP }
                    'R' => { self.rooks[0] |= bit; BoardPiece::WROOK }
                    'Q' => { self.queens[0] |= bit; BoardPiece::WQUEEN }
                    'K' => { self.kings[0] |= bit; BoardPiece::WKING }
                    'p' => { self.pawns[1] |= bit; BoardPiece::BPAWN }
                    'n' => { self.knights[1] |= bit; BoardPiece::BKNIGHT }
                    'b' => { self.bishops[1] |= bit; BoardPiece::BBISHOP }
                    'r' => { self.rooks[1] |= bit; BoardPiece::BROOK }
                    'q' => { self.queens[1] |= bit; BoardPiece::BQUEEN }
                    'k' => { self.kings[1] |= bit; BoardPiece::BKING }
                    _ => return Err("Invalid FEN: unknown piece character"),
                };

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
        let side_idx = self.active_player as usize;

        // Check only the active player's pieces
        (self.knights[side_idx] 
            | self.bishops[side_idx] 
            | self.rooks[side_idx] 
            | self.queens[side_idx]) != 0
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
        match player_side {
            Side::WHITE => {
                0
            },
            Side::BLACK => {
                1
            },
            Side::NONE => {
                2
            }
        }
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
        let index = self.player_index(attacking_side);
        let defender_index = 1 - index;
        
        let defender_king_bb = self.kings[defender_index];
        let occ = self.occupied ^ defender_king_bb;

        // 1. Pawns
        let pawns = self.pawns[index];
        if attacking_side == Side::BLACK {  
            attacks |= black_pawn_attacks(pawns);
        } else {
            attacks |= white_pawn_attacks(pawns);
        }

        // 2. Knights
        let mut knights = self.knights[index];
        while knights != 0 {
            attacks |= KNIGHT_ATTACKS[knights.trailing_zeros() as usize];
            knights &= knights - 1;
        }

        // 3. Kings
        let mut kings = self.kings[index];
        while kings != 0 {
            attacks |= KING_ATTACKS[kings.trailing_zeros() as usize];
            kings &= kings - 1;
        }

        // 4. Sliders (Bishops, Rooks, Queens)
        let mut bishops = self.bishops[index] | self.queens[index];
        while bishops != 0 {
            attacks |= bishop_attack_paths(bishops.trailing_zeros() as u8, occ);
            bishops &= bishops - 1;
        }

        let mut rooks = self.rooks[index] | self.queens[index];
        while rooks != 0 {
            attacks |= rook_attack_paths(rooks.trailing_zeros() as u8, occ);
            rooks &= rooks - 1;
        }

        attacks
    }
    
    // Used for King Safety 
    pub fn is_square_attacked(&self, sq: usize, attacking_side: Side) -> bool {
        let attacker_idx = self.player_index(attacking_side);
        let defender_idx = 1 - attacker_idx;
        let occ = self.occupied;

        // 1. Pawns, Knights, Kings (1-cycle L1 bitboard masks, zero shifts or branches)
        if (PAWN_ATTACKS[defender_idx][sq] & self.pawns[attacker_idx]) != 0 {
            return true;
        }
            
        // 2. Knights & Kings (1-cycle L1 bitboard masks)
        if (KNIGHT_ATTACKS[sq] & self.knights[attacker_idx]) != 0 {
            return true;
        }
        if (KING_ATTACKS[sq] & self.kings[attacker_idx]) != 0 {
            return true;
        }

        // 3. Diagonal Sliders (Bishops & Queens)
        let bishops_queens = self.bishops[attacker_idx] | self.queens[attacker_idx];
        if bishops_queens != 0 && (bishop_attack_paths(sq as u8, occ) & bishops_queens) != 0 {
            return true;
        }

        // 4. Orthogonal Sliders (Rooks & Queens)
        let rooks_queens = self.rooks[attacker_idx] | self.queens[attacker_idx];
        if rooks_queens != 0 && (rook_attack_paths(sq as u8, occ) & rooks_queens) != 0 {
            return true;
        }

        false
    }

    // Check if current player can capture opponent King
    pub fn is_previous_player_king_in_check(&self) -> bool {
        let opponent_index = self.player_index(self.opponent_player());
        let opponent_king_sq = self.kings[opponent_index].trailing_zeros() as usize;
        self.is_square_attacked(opponent_king_sq, self.active_player)
    }

    // Check if current board is in check
    pub fn is_in_check(&self) -> bool {
        let current_player_index = self.player_index(self.active_player);
        let current_king_sq = self.kings[current_player_index].trailing_zeros() as usize;
        self.is_square_attacked(current_king_sq, self.opponent_player())
    }

    // Generate Pseudo-Moves - Only Validate King Safety for Castle / King Movement
    #[allow(clippy::too_many_arguments)]
    pub fn generate_moves(
        &mut self,
        gen_moves: &mut ArrayVec<ForwardMove, 128>,
        pv_move_hint: ForwardMove,
        tt_move: ForwardMove,
        ply_idx: i16,
        killer_move_table: &[[ForwardMove; 2]; 64],
        butterfly_history: &[[[i16; 64]; 64]; 2],
        capture_history: &[[[i16; 13]; 64]; 13],
        cont_1ply: &[[i16; 64]; 13],
        cont_2ply: &[[i16; 64]; 13],
        only_tactical: bool,
    ) {
        let player_index = self.player_index(self.active_player);
        let opp_index = self.player_index(self.opponent_player());

        // Generate Moves
        king_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history);
        knight_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history);
        rook_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history);
        bishop_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history,);
        queen_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history);

        match self.active_player {
            Side::WHITE => {
                white_pawn_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history);
            }
            Side::BLACK => {
                black_pawn_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history);
            }
            Side::NONE => {}
        }

        let has_tt = tt_move.move_type != MoveFlag::NULL;
        let has_pv = pv_move_hint.move_type != MoveFlag::NULL && (!has_tt || pv_move_hint != tt_move);

        // 2. Fast path for Quiescence Search (`only_tactical == true`):
        // No killers and no quiet moves exist in `gen_moves`—only check TT/PV overrides!
        if only_tactical {
            if has_tt || has_pv {
                for m in gen_moves.iter_mut() {
                    if has_tt && *m == tt_move {
                        m.pv_score = 32_000;
                    } else if has_pv && *m == pv_move_hint {
                        m.pv_score = 28_000;
                    }
                }
            }
            return;
        }

        // 3. Main Search Scoring: Resolve unique killers once outside the loop
        let k0 = killer_move_table[(ply_idx as usize) & 63][0];
        let k1 = killer_move_table[(ply_idx as usize) & 63][1];

        let has_k0 = k0.move_type != MoveFlag::NULL
            && (!has_tt || k0 != tt_move)
            && (!has_pv || k0 != pv_move_hint);
        let has_k1 = k1.move_type != MoveFlag::NULL
            && (!has_tt || k1 != tt_move)
            && (!has_pv || k1 != pv_move_hint)
            && (!has_k0 || k1 != k0);

        let side_history = &butterfly_history[player_index];

        for m in gen_moves.iter_mut() {
            // Priority overrides (TT > PV > Killer 0 > Killer 1)
            if has_tt && *m == tt_move {
                m.pv_score = 32_000;
            } else if has_pv && *m == pv_move_hint {
                m.pv_score = 28_000;
            } else if has_k0 && *m == k0 {
                m.pv_score = 500;
            } else if has_k1 && *m == k1 {
                m.pv_score = 400;
            } else if m.is_quiet() {
                // Unmatched quiet moves: combine Butterfly + 1-ply + 2-ply history
                let start_sq = m.start_sq as usize;
                let end_sq = m.end_sq as usize;
                let mover = self.mailbox_piece(m.start_sq) as usize;

                let total = side_history[start_sq][end_sq] as i32
                    + cont_1ply[mover][end_sq] as i32
                    + cont_2ply[mover][end_sq] as i32;

                m.pv_score = (total >> 2) as i16;
            }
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

        match move_piece {
            BoardPiece::WPAWN | BoardPiece::BPAWN => self.pawns[player_index] ^= from_to_bb,
            BoardPiece::WBISHOP | BoardPiece::BBISHOP => self.bishops[player_index] ^= from_to_bb,
            BoardPiece::WKNIGHT | BoardPiece::BKNIGHT => self.knights[player_index] ^= from_to_bb,
            BoardPiece::WROOK | BoardPiece::BROOK => self.rooks[player_index] ^= from_to_bb,
            BoardPiece::WQUEEN | BoardPiece::BQUEEN => self.queens[player_index] ^= from_to_bb,
            BoardPiece::WKING | BoardPiece::BKING => self.kings[player_index] ^= from_to_bb,
            BoardPiece::NONE => return,
        }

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

        match remove_piece {
            BoardPiece::WPAWN | BoardPiece::BPAWN => self.pawns[player_index] ^= sq_bb,
            BoardPiece::WBISHOP | BoardPiece::BBISHOP => self.bishops[player_index] ^= sq_bb,
            BoardPiece::WKNIGHT | BoardPiece::BKNIGHT => self.knights[player_index] ^= sq_bb,
            BoardPiece::WROOK | BoardPiece::BROOK => self.rooks[player_index] ^= sq_bb,
            BoardPiece::WQUEEN | BoardPiece::BQUEEN => self.queens[player_index] ^= sq_bb,
            BoardPiece::WKING | BoardPiece::BKING => self.kings[player_index] ^= sq_bb,
            BoardPiece::NONE => return,
        }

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

        match piece_type {
            BoardPiece::WPAWN | BoardPiece::BPAWN => self.pawns[player_index] ^= sq_bb,
            BoardPiece::WBISHOP | BoardPiece::BBISHOP => self.bishops[player_index] ^= sq_bb,
            BoardPiece::WKNIGHT | BoardPiece::BKNIGHT => self.knights[player_index] ^= sq_bb,
            BoardPiece::WROOK | BoardPiece::BROOK => self.rooks[player_index] ^= sq_bb,
            BoardPiece::WQUEEN | BoardPiece::BQUEEN => self.queens[player_index] ^= sq_bb,
            BoardPiece::WKING | BoardPiece::BKING => self.kings[player_index] ^= sq_bb,
            BoardPiece::NONE => return,
        }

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

    pub fn does_move_cross_king_bucket(&self, forward_move: ForwardMove) -> bool {
        let move_piece = self.mailbox_piece(forward_move.start_sq);
        let is_wking = move_piece == BoardPiece::WKING;
        let is_bking = move_piece == BoardPiece::BKING;

        // Only King moves can ever alter a king bucket or horizontal mirror line
        (is_wking || is_bking) && {
            let is_black = is_bking;
            let (before, after) = Self::get_normalized_king_state(forward_move.start_sq, is_black);
            let (next_bucket, next_mirror) = Self::get_normalized_king_state(forward_move.end_sq, is_black);
            (before != next_bucket) || (after != next_mirror)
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

    // Create from Scratch
    pub fn create_accumulator_from_scratch(&mut self, accumulators: &mut AccumulatorHistory) {
        // 1. Retrieve raw bitboard king squares for coordinate mapping references
        let w_king_sq = self.kings[Side::WHITE as usize].trailing_zeros() as u8;
        let b_king_sq = self.kings[Side::BLACK as usize].trailing_zeros() as u8;
        
        // Grab current accumulator frame using explicit slice indexing
        let current_frame = &mut accumulators.moves[self.ply];
        let target_white: &mut [i16; 256] = &mut current_frame.white;
        let target_black: &mut [i16; 256] = &mut current_frame.black;

        // Reset accumulation tracks to a perfectly clean, quiet baseline
        target_white.fill(0);
        target_black.fill(0);

        // =========================================================================
        // --- EXTRACTION MATRIX VIA self.all_pieces ---
        // White tracks all non-king White pieces + ALL Black pieces.
        // Black tracks all non-king Black pieces + ALL White pieces.
        // =========================================================================
        let white_occupied = self.all_pieces[Side::WHITE as usize];
        let black_occupied = self.all_pieces[Side::BLACK as usize];

        let mut white_pieces_bitboard = (white_occupied & !self.kings[Side::WHITE as usize]) | black_occupied;
        let mut black_pieces_bitboard = (black_occupied & !self.kings[Side::BLACK as usize]) | white_occupied;

        // Allocate local index collector arrays matching your exact 35 token ceiling
        let mut white_indices = [0usize; 35];
        let mut black_indices = [0usize; 35];
        let mut w_count = 0;
        let mut b_count = 0;

        // Pass 1: Gather White Perspective Positional Features
        while white_pieces_bitboard != 0 {
            let sq = white_pieces_bitboard.trailing_zeros() as u8;
            let piece = self.mailbox[sq as usize];

            let w_idx = get_feature_index(w_king_sq, piece, sq, false);
            white_indices[w_count] = w_idx;
            w_count += 1;
            
            white_pieces_bitboard &= white_pieces_bitboard - 1;
        }

        // Pass 2: Gather Black Perspective Positional Features
        while black_pieces_bitboard != 0 {
            let sq = black_pieces_bitboard.trailing_zeros() as u8;
            let piece = self.mailbox[sq as usize];

            let b_idx = get_feature_index(b_king_sq, piece, sq, true);
            black_indices[b_count] = b_idx;
            b_count += 1;
            
            black_pieces_bitboard &= black_pieces_bitboard - 1;
        }

        // =========================================================================
        // --- ADD GLOBAL CASTLING RIGHTS TO THE INDEX TRACKS (Indices 22528-22531) ---
        // =========================================================================
        let raw_rights = self.castling_rights & 0x0F; // bit 0=wK, 1=wQ, 2=bK, 3=bQ

        // Horizontal king-file mirroring flags (oriented via ^ 56 for Black so files A..H stay consistent)
        let mirror_w = ((w_king_sq & 7) >= 4) as u8;
        let mirror_b = (((b_king_sq ^ 56) & 7) >= 4) as u8;

        // Swaps BOTH bit 0<->1 (own K/Q) AND bit 2<->3 (enemy K/Q) when mirror == 1
        let swap_kq = |rights: u8, mirror: u8| -> u8 {
            let diff = ((rights ^ (rights >> 1)) & 0b0101) * mirror;
            rights ^ (diff | (diff << 1))
        };

        // White Perspective Castling Loop: [wK, wQ, bK, bQ] mirrored by mirror_w
        let mut w_rights = swap_kq(raw_rights, mirror_w);
        while w_rights != 0 && w_count < 35 {
            let offset = w_rights.trailing_zeros() as usize;
            white_indices[w_count] = CASTLING_BASE + offset;
            w_count += 1;
            w_rights &= w_rights - 1;
        }

        // Black Perspective Castling Loop: [bK, bQ, wK, wQ] mirrored by mirror_b
        let b_base_rights = ((raw_rights >> 2) | (raw_rights << 2)) & 0x0F;
        let mut b_rights = swap_kq(b_base_rights, mirror_b);
        while b_rights != 0 && b_count < 35 {
            let offset = b_rights.trailing_zeros() as usize;
            black_indices[b_count] = CASTLING_BASE + offset;
            b_count += 1;
            b_rights &= b_rights - 1;
        }

        let weights = &self.nnue_network.l1_weights;

        // Loop 1: Process White Perspective Completely
        for idx in 0..w_count {
            let w_row = &weights[white_indices[idx]];
            for i in 0..256 {
                target_white[i] = target_white[i].wrapping_add(w_row[i]);
            }
        }

        // Loop 2: Process Black Perspective Completely
        for idx in 0..b_count {
            let b_row = &weights[black_indices[idx]];
            for i in 0..256 {
                target_black[i] = target_black[i].wrapping_add(b_row[i]);
            }
        }
    }

    pub fn evaluate(
        &mut self, 
        accumulators: &mut AccumulatorHistory, 
        buffer: &mut NnueInferenceBuffer,
        history: &mut [UndoMove],
    ) -> i16 {
        let ply = self.ply;

        // --- TRUE LAZY BACKFILL: Materialize accumulator only when evaluate() is actually called ---
        if ply > 0 && !history[ply - 1].is_acc_computed() {
            // 1. Walk backward to find the nearest computed ancestor or a full-refresh boundary
            let mut curr = ply - 1;
            while curr > 0
                && !history[curr - 1].is_acc_computed()
                && !history[curr].needs_acc_refresh()
            {
                curr -= 1;
            }

            if history[curr].needs_acc_refresh() {
                // A king crossed a bucket somewhere along this branch: full refresh directly into `ply`
                self.create_accumulator_from_scratch(accumulators);
                history[ply - 1].acc_state = AccState::Computed;
            } else {
                // 2. Step forward from `curr..ply`, applying pending incremental deltas
                for step in curr..ply {
                    let undo = history[step];
                    if undo.move_type() == MoveFlag::NULL {
                        accumulators.moves[step + 1] = accumulators.moves[step];
                    } else {
                        self.apply_incremental_delta(accumulators, step, undo);
                    }
                    history[step].acc_state = AccState::Computed;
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

        // --- STEP 0: ACCUMULATOR MAPPING (Scale: 128 -> 1.0 == 127) ---
        let (l2_act, l2_opp) = buffer.l2_inputs.split_at_mut(256);
        for i in 0..256 {
            l2_act[i] = active_acc[i].clamp(0, 127) as i8;
        }
        for i in 0..256 {
            l2_opp[i] = opp_acc[i].clamp(0, 127) as i8;
        }

        let l2_inputs = &mut buffer.l2_inputs;

        // --- STEP 2: HIDDEN LAYER 2 (512 -> 32) | 128 * 64 = 8192 -> >> 6 == 128 ---
        let l3_inputs = &mut buffer.l3_inputs;
        let l2_weights = &self.nnue_network.l2_weights;
        let l2_biases = &self.nnue_network.l2_biases;

        for neuron in 0..32 {
            let weights = &l2_weights[neuron];
            let mut sum = l2_biases[neuron];

            for i in 0..512 {
                sum += (l2_inputs[i] as i32) * (weights[i] as i32);
            }

            l3_inputs[neuron] = (sum >> 6).clamp(0, 127) as i8;
        }

        // --- STEP 3: HIDDEN LAYER 3 (32 -> 32) | 128 * 64 = 8192 -> >> 6 == 128 ---
        let l4_inputs = &mut buffer.l4_inputs;
        let l3_weights = &self.nnue_network.l3_weights;
        let l3_biases = &self.nnue_network.l3_biases;

        for neuron in 0..32 {
            let weights = &l3_weights[neuron];
            let mut sum = l3_biases[neuron];

            for i in 0..32 {
                sum += (l3_inputs[i] as i32) * (weights[i] as i32);
            }

            l4_inputs[neuron] = (sum >> 6).clamp(0, 127) as i8;
        }

        // --- STEP 4: OUTPUT LAYER (32 -> 1) | 128 * 64 = 8192 ---
        let out_weights = &self.nnue_network.output_weights;
        let mut final_sum = self.nnue_network.output_bias;

        for i in 0..32 {
            final_sum += (l4_inputs[i] as i32) * (out_weights[i] as i32);
        }

        // --- STEP 5: FINAL CENTIPAWN OUTPUT SCALING & SHIFT (÷ 8192 * 360) ---
        ((final_sum * 360) >> 13) as i16
    }

    // Progresses the network forward incrementally during move making
    pub fn apply_incremental_delta(
        &self,
        accumulators: &mut AccumulatorHistory,
        step: usize,
        undo: UndoMove,
    ) {
        let move_piece = undo.moved_piece;
        let move_type = undo.move_type();
        let captured_piece = undo.captured_piece();
        let moving_side = piece_player(move_piece);

        // King squares are guaranteed unchanged along any non-refresh `Dirty` chain
        let w_king_sq = self.kings[Side::WHITE as usize].trailing_zeros() as u8;
        let b_king_sq = self.kings[Side::BLACK as usize].trailing_zeros() as u8;

        // 1. Resolve target piece (handles promotions)
        let added_piece = match move_type {
            MoveFlag::PROMOTIONQUEEN  => [BoardPiece::WQUEEN,  BoardPiece::BQUEEN][moving_side],
            MoveFlag::PROMOTIONROOK   => [BoardPiece::WROOK,   BoardPiece::BROOK][moving_side],
            MoveFlag::PROMOTIONBISHOP => [BoardPiece::WBISHOP, BoardPiece::BBISHOP][moving_side],
            MoveFlag::PROMOTIONKNIGHT => [BoardPiece::WKNIGHT, BoardPiece::BKNIGHT][moving_side],
            _ => move_piece,
        };

        // 2. Split accumulator history into read-only parent (step) and mutable child (step + 1)
        let (left, right) = accumulators.moves.split_at_mut(step + 1);
        let prev_acc = &left[step];
        let curr_acc = &mut right[0];

        let curr_white = &mut curr_acc.white;
        let curr_black = &mut curr_acc.black;
        let prev_white = &prev_acc.white;
        let prev_black = &prev_acc.black;

        let weights = &self.nnue_network.l1_weights;

        // 3. Fused Copy + Moving Piece + Capture Delta (Single Pass per Perspective)
        if move_piece == BoardPiece::WKING {
            curr_white.copy_from_slice(prev_white);
        } else {
            let w_rem = &weights[get_feature_index(w_king_sq, move_piece, undo.start_sq, false)];
            let w_add = &weights[get_feature_index(w_king_sq, added_piece, undo.end_sq, false)];

            if captured_piece != BoardPiece::NONE {
                let w_cap = &weights[get_feature_index(w_king_sq, captured_piece, undo.capture_sq, false)];
                for i in 0..256 {
                    curr_white[i] = prev_white[i]
                        .wrapping_add(w_add[i])
                        .wrapping_sub(w_rem[i])
                        .wrapping_sub(w_cap[i]);
                }
            } else {
                for i in 0..256 {
                    curr_white[i] = prev_white[i].wrapping_add(w_add[i]).wrapping_sub(w_rem[i]);
                }
            }
        }

        if move_piece == BoardPiece::BKING {
            curr_black.copy_from_slice(prev_black);
        } else {
            let b_rem = &weights[get_feature_index(b_king_sq, move_piece, undo.start_sq, true)];
            let b_add = &weights[get_feature_index(b_king_sq, added_piece, undo.end_sq, true)];

            if captured_piece != BoardPiece::NONE {
                let b_cap = &weights[get_feature_index(b_king_sq, captured_piece, undo.capture_sq, true)];
                for i in 0..256 {
                    curr_black[i] = prev_black[i]
                        .wrapping_add(b_add[i])
                        .wrapping_sub(b_rem[i])
                        .wrapping_sub(b_cap[i]);
                }
            } else {
                for i in 0..256 {
                    curr_black[i] = prev_black[i].wrapping_add(b_add[i]).wrapping_sub(b_rem[i]);
                }
            }
        }

        // 4. Castling Rook Delta (if castling stays within the same king bucket)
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
            let b_r_rem = &weights[get_feature_index(b_king_sq, rook_piece, rook_from, true)];
            let b_r_add = &weights[get_feature_index(b_king_sq, rook_piece, rook_to, true)];

            for i in 0..256 {
                curr_white[i] = curr_white[i].wrapping_add(w_r_add[i]).wrapping_sub(w_r_rem[i]);
                curr_black[i] = curr_black[i].wrapping_add(b_r_add[i]).wrapping_sub(b_r_rem[i]);
            }
        }

        // 5. Subtract lost castling-right features (recomputed deterministically from UndoMove)
        let post_castle_rights = undo.prev_castle_rights
            & CASTLING_SPOILERS[undo.start_sq as usize]
            & CASTLING_SPOILERS[undo.end_sq as usize];
        let raw_lost = (undo.prev_castle_rights & !post_castle_rights) & 0x0F;

        if raw_lost != 0 {
            let mirror_w = ((w_king_sq & 7) >= 4) as u8;
            let mirror_b = (((b_king_sq ^ 56) & 7) >= 4) as u8;

            let swap_kq = |rights: u8, mirror: u8| -> u8 {
                let diff = ((rights ^ (rights >> 1)) & 0b0101) * mirror;
                rights ^ (diff | (diff << 1))
            };

            let mut w_lost = swap_kq(raw_lost, mirror_w);
            while w_lost != 0 {
                let row = &weights[CASTLING_BASE + (w_lost.trailing_zeros() as usize)];
                for i in 0..256 {
                    curr_white[i] = curr_white[i].wrapping_sub(row[i]);
                }
                w_lost &= w_lost - 1;
            }

            let b_base_lost = ((raw_lost >> 2) | (raw_lost << 2)) & 0x0F;
            let mut b_lost = swap_kq(b_base_lost, mirror_b);
            while b_lost != 0 {
                let row = &weights[CASTLING_BASE + (b_lost.trailing_zeros() as usize)];
                for i in 0..256 {
                    curr_black[i] = curr_black[i].wrapping_sub(row[i]);
                }
                b_lost &= b_lost - 1;
            }
        }
    }

    pub fn has_non_pawn_material_for_active_side(&self) -> bool {
        let side = self.active_player as usize;
        (self.knights[side] | self.bishops[side] | self.rooks[side] | self.queens[side]) != 0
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
        let pool = attackers_pool & self.all_pieces[stm];
        if pool == 0 {
            return (0, BoardPiece::NONE);
        }

        let pawns = pool & self.pawns[stm];
        if pawns != 0 {
            return (pawns.trailing_zeros() as u8, if stm == 0 { BoardPiece::WPAWN } else { BoardPiece::BPAWN });
        }

        let knights = pool & self.knights[stm];
        if knights != 0 {
            return (knights.trailing_zeros() as u8, if stm == 0 { BoardPiece::WKNIGHT } else { BoardPiece::BKNIGHT });
        }

        let bishops = pool & self.bishops[stm];
        if bishops != 0 {
            return (bishops.trailing_zeros() as u8, if stm == 0 { BoardPiece::WBISHOP } else { BoardPiece::BBISHOP });
        }

        let rooks = pool & self.rooks[stm];
        if rooks != 0 {
            return (rooks.trailing_zeros() as u8, if stm == 0 { BoardPiece::WROOK } else { BoardPiece::BROOK });
        }

        let queens = pool & self.queens[stm];
        if queens != 0 {
            return (queens.trailing_zeros() as u8, if stm == 0 { BoardPiece::WQUEEN } else { BoardPiece::BQUEEN });
        }

        let kings = pool & self.kings[stm];
        if kings != 0 {
            return (kings.trailing_zeros() as u8, if stm == 0 { BoardPiece::WKING } else { BoardPiece::BKING });
        }

        (0, BoardPiece::NONE)
    }

    /// Aggregates non-sliding attackers targeting a square using your native function hooks.
    pub fn get_leaper_attacks_to(&self, target_sq: u8) -> u64 {
        let target_bb = 1u64 << target_sq;

        // Knights & Kings
        let mut leapers = KNIGHT_ATTACKS[target_sq as usize] & (self.knights[0] | self.knights[1]);
        leapers |= KING_ATTACKS[target_sq as usize] & (self.kings[0] | self.kings[1]);

        // White Pawns attacking target_sq (located south-west/south-east of target)
        let white_pawn_attackers = ((target_bb >> 9) & NOT_H_FILE) | ((target_bb >> 7) & NOT_A_FILE);
        leapers |= white_pawn_attackers & self.pawns[0];

        // Black Pawns attacking target_sq (located north-west/north-east of target)
        let black_pawn_attackers = ((target_bb << 7) & NOT_H_FILE) | ((target_bb << 9) & NOT_A_FILE);
        leapers |= black_pawn_attackers & self.pawns[1];

        leapers
    }

    /// Generates sliding attacks on the fly using your engine's ray paths.
    fn get_slider_attackers(&self, target_sq: u8, occupied: u64) -> u64 {
        let queens = self.queens[0] | self.queens[1];
        (bishop_attack_paths(target_sq, occupied) & (self.bishops[0] | self.bishops[1] | queens))
            | (rook_attack_paths(target_sq, occupied) & (self.rooks[0] | self.rooks[1] | queens))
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

        let kings_attacking = KING_ATTACKS[m.end_sq as usize] & (self.kings[0] | self.kings[1]);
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
