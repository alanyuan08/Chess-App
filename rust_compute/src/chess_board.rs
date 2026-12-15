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
    l1_classifier: &'static L1Classifier
}

pub const WHITE_KINGSIDE: u8 = 0b0001; // 1
pub const WHITE_QUEENSIDE: u8 = 0b0010; // 2
pub const BLACK_KINGSIDE: u8 = 0b0100; // 4
pub const BLACK_QUEENSIDE: u8 = 0b1000; // 8

impl ChessBoard {
    // A constructor-like associated function
    // [0] - White / [1] - Black
    pub fn new(
        nnue_network: &'static NnueNetwork,
        l1_classifier: &'static L1Classifier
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
            l1_classifier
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
            self.zobrist_hash = self.compute_init_zobrist();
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
        self.zobrist_hash = self.compute_init_zobrist();
        self.create_accumulator_from_scratch(accumulators);

        Ok(())
    }
    
    // Null Move Pruning Zugzwang
    #[inline]
    pub fn has_major_pieces(&self) -> bool {
        let side_idx = self.active_player as usize;

        // Check only the active player's pieces
        (self.knights[side_idx] 
            | self.bishops[side_idx] 
            | self.rooks[side_idx] 
            | self.queens[side_idx]) != 0
    }

    // Compute Init Zobritist
    pub fn compute_init_zobrist(&self) -> u64 { 
        let mut hash = 0u64;

        // If piece_idx is 'Empty', this XORs with 0, which does nothing.
        for (index, piece) in self.mailbox.iter().enumerate() {
            let piece_idx = piece_type_zobrist(*piece);
            hash ^= ZOBRIST_TABLE_MAP[piece_idx][index];
        }

        // Side to Move
        hash ^= ZOBRIST_SIDE_TO_MOVE[active_player_zobrist(self.active_player)];

        // Castling
        hash ^= ZOBRIST_CASTLING[self.castling_rights as usize];

        // En Passant
        hash ^= ZOBRIST_EN_PASSANT[en_passant_zobrist(self.en_passant)];

        hash
    }

    // Return Opponent 
    #[inline]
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
    #[inline]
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
    #[inline]
    pub fn castle_rights(&self) -> u8 {   
        self.castling_rights
    }

    // Return En Passant
    #[inline]
    pub fn en_passant(&self) -> u8 {   
        self.en_passant
    }

    // Return En Passant as a board
    #[inline]
    pub fn en_passant_board(&self) -> u64 {   
         1u64 <<  self.en_passant
    }

    // Return Zobrist Hash
    #[inline]
    pub fn zobrist_hash(&self) -> u64 {   
        self.zobrist_hash
    }

    // Return Active Player
    #[inline]
    pub fn active_player(&self) -> Side {   
        self.active_player
    }

    // Return Mailbox Piece
    #[inline]
    pub fn mailbox_piece(&self, target: u8) -> BoardPiece {   
        self.mailbox[target as usize]
    }

    // Used to Calculate Castling / King Safety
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

    // Check if current player can capture opponent King
    pub fn is_previous_player_king_in_check(&mut self) -> bool {
        let _curr_attack_targets = self.compute_attack_targets(self.active_player);

        let opponent_index = self.player_index(self.opponent_player());
        (self.kings[opponent_index] & _curr_attack_targets) != 0
    }

    // Check if current board is in check
    pub fn is_in_check(&mut self) -> bool {
        let _curr_opp_attack_targets = self.compute_attack_targets(self.opponent_player());

        let current_player_index = self.player_index(self.active_player);
        (self.kings[current_player_index] & _curr_opp_attack_targets) != 0
    }

    // Generate Pseudo-Moves - Only Validate King Safety for Castle / King Movement
    #[allow(clippy::too_many_arguments)]
    pub fn generate_moves(
        &mut self,
        gen_moves: &mut ArrayVec<ForwardMove, 256>,
        pv_move_hint: ForwardMove,
        tt_move: ForwardMove,
        ply_idx: i16,
        killer_move_table: &[[ForwardMove; 2]; 64],
        butterfly_history: &[[[i16; 64]; 64]; 2],
        capture_history: &[[[i16; 13]; 64]; 13],
        cont_1ply: &[[i16; 64]; 13],
        cont_2ply: &[[i16; 64]; 13],
        only_tactical: bool,
        is_super_quiet: bool,
        is_high_volatility: bool,
    ) {
        let player_index = self.player_index(self.active_player);
        let opp_index = self.player_index(self.opponent_player());
        let _opponent_attack_targets = self.compute_attack_targets(self.opponent_player());

        // Compute SEE threshold once from NNUE q-search volatility:
        // High volatility (-120): rescues tactical sacrifices that start a hidden q-search sequence
        // Super quiet (+50): pushes marginal captures below Killers (500/400) & top quiet history
        let see_threshold: i16 = ((is_super_quiet as i16) * 50) - ((is_high_volatility as i16) * 120);

        // Generate Moves
        king_moves(self, player_index, opp_index, _opponent_attack_targets, gen_moves, only_tactical, capture_history);
        knight_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history, see_threshold);
        rook_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history, see_threshold);
        bishop_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history, see_threshold);
        queen_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history, see_threshold);

        match self.active_player {
            Side::WHITE => {
                white_pawn_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history);
            }
            Side::BLACK => {
                black_pawn_moves(self, player_index, opp_index, gen_moves, only_tactical, capture_history);
            }
            Side::NONE => {}
        }

        let has_valid_tt = (tt_move.move_type != MoveFlag::NULL) as i16;
        // PV is valid only if it's not a NULL move and not identical to the higher-priority TT move
        let has_valid_pv = (pv_move_hint.move_type != MoveFlag::NULL
            && (has_valid_tt == 0 || pv_move_hint != tt_move)) as i16;

        // Skip killer lookups completely when only_tactical is true
        let (has_k0, has_k1, k0, k1) = if !only_tactical {
            let k0 = killer_move_table[ply_idx as usize][0];
            let k1 = killer_move_table[ply_idx as usize][1];

            let is_k0_dup = (has_valid_tt != 0 && k0 == tt_move)
                || (has_valid_pv != 0 && k0 == pv_move_hint);
            let is_k1_dup = (has_valid_tt != 0 && k1 == tt_move)
                || (has_valid_pv != 0 && k1 == pv_move_hint);

            (
                (k0.move_type != MoveFlag::NULL && !is_k0_dup) as i16,
                (k1.move_type != MoveFlag::NULL && !is_k1_dup) as i16,
                k0,
                k1,
            )
        } else {
            (0, 0, ForwardMove::NULL_MOVE, ForwardMove::NULL_MOVE)
        };

        let side_history = &butterfly_history[player_index];

        for m in gen_moves.iter_mut() {
            // 1. Evaluate matching properties using strict i16 bitwise mapping
            let is_tt = has_valid_tt & (*m == tt_move) as i16;
            let is_pv = (1 - is_tt) * (has_valid_pv & (*m == pv_move_hint) as i16);
            let is_k0 = (1 - is_tt) * (1 - is_pv) * (has_k0 & (*m == k0) as i16);
            let is_k1 = (1 - is_tt) * (1 - is_pv) * (1 - is_k0) * (has_k1 & (*m == k1) as i16);

            // 2. Accumulate values over a strict linear i16 equation (TT=32000 > PV=28000 > K0=500 > K1=400)
            let added_score =
                (is_tt * 32_000) + (is_pv * 28_000) + (is_k0 * 500) + (is_k1 * 400);

            // 3. Apply combined quiet history (Butterfly + 1-ply + 2-ply) normalized to [-350..=350]
            let remains_unchanged = 1 - is_tt - is_pv - is_k0 - is_k1;
            let is_unmatched_quiet = remains_unchanged & (m.is_quiet() as i16);

            let hist_score = if is_unmatched_quiet != 0 {
                let start_sq = m.start_sq as usize;
                let end_sq = m.end_sq as usize;
                let mover = self.mailbox_piece(m.start_sq) as usize;

                let total = side_history[start_sq][end_sq] as i32
                    + cont_1ply[mover][end_sq] as i32
                    + cont_2ply[mover][end_sq] as i32;

                (total / 3) as i16
            } else {
                0
            };

            m.pv_score = (m.pv_score * remains_unchanged) + added_score + hist_score;
        }

        gen_moves.sort_unstable_by_key(|cmd| -cmd.pv_score);
    }

    // helper method for move piece
    fn _move_piece(&mut self, move_command: ForwardMove) {
        // Remove Start Piece / Add End Piece
        let piece_type = piece_type_zobrist(self.mailbox[move_command.start_sq as usize]);

        self.zobrist_hash ^= ZOBRIST_TABLE_MAP[piece_type][move_command.start_sq as usize];
        self.zobrist_hash ^= ZOBRIST_TABLE_MAP[piece_type][move_command.end_sq as usize];

        let move_piece = self.mailbox[move_command.start_sq as usize];
        let player_index = self.player_index(piece_player(move_piece));

        match move_piece {
            BoardPiece::WPAWN | BoardPiece::BPAWN=> {
                self.pawns[player_index] ^= 1u64 << move_command.start_sq;
                self.pawns[player_index] ^= 1u64 << move_command.end_sq;
            },
            BoardPiece::WBISHOP | BoardPiece::BBISHOP => {
                self.bishops[player_index] ^= 1u64 << move_command.start_sq;
                self.bishops[player_index] ^= 1u64 << move_command.end_sq;
            },
            BoardPiece::WKNIGHT | BoardPiece::BKNIGHT => {
                self.knights[player_index] ^= 1u64 << move_command.start_sq;
                self.knights[player_index] ^= 1u64 << move_command.end_sq;
            },
            BoardPiece::WROOK | BoardPiece::BROOK => {
                self.rooks[player_index] ^= 1u64 << move_command.start_sq;
                self.rooks[player_index] ^= 1u64 << move_command.end_sq;
            },
            BoardPiece::WQUEEN | BoardPiece::BQUEEN => {
                self.queens[player_index] ^= 1u64 << move_command.start_sq;
                self.queens[player_index] ^= 1u64 << move_command.end_sq;
            },
            BoardPiece::WKING | BoardPiece::BKING=> {
                self.kings[player_index] ^= 1u64 << move_command.start_sq;
                self.kings[player_index] ^= 1u64 << move_command.end_sq;
            },
            BoardPiece::NONE => {
                return;
            },
        }

        self.mailbox[move_command.start_sq as usize] = BoardPiece::NONE;
        self.mailbox[move_command.end_sq as usize] = move_piece;

        self.all_pieces[player_index] &= !(1u64 << move_command.start_sq);
        self.all_pieces[player_index] |= 1u64 << move_command.end_sq;

        self.occupied &= !(1u64 << move_command.start_sq);
        self.occupied |= 1u64 << move_command.end_sq;
    }

    // helper method for remove piece
    fn _remove_piece(&mut self, remove_sq: usize) {
        // Update Zobrist
        let remove_piece_type = piece_type_zobrist(self.mailbox[remove_sq]);
        self.zobrist_hash ^= ZOBRIST_TABLE_MAP[remove_piece_type][remove_sq];

        let remove_piece = self.mailbox[remove_sq];
        let player_index = self.player_index(piece_player(remove_piece));

        match remove_piece {
            BoardPiece::WPAWN | BoardPiece::BPAWN => {
                self.pawns[player_index] ^= 1u64 << remove_sq;
            },
            BoardPiece::WBISHOP | BoardPiece::BBISHOP => {
                self.bishops[player_index] ^= 1u64 << remove_sq;
            },
            BoardPiece::WKNIGHT | BoardPiece::BKNIGHT => {
                self.knights[player_index] ^= 1u64 << remove_sq;
            },
            BoardPiece::WROOK | BoardPiece::BROOK => {
                self.rooks[player_index] ^= 1u64 << remove_sq;
            },
            BoardPiece::WQUEEN | BoardPiece::BQUEEN => {
                self.queens[player_index] ^= 1u64 << remove_sq;
            },
            BoardPiece::WKING | BoardPiece::BKING=> {
                self.kings[player_index] ^= 1u64 << remove_sq;
            },
            BoardPiece::NONE => {
                return;
            },
        }

        self.mailbox[remove_sq] = BoardPiece::NONE;
        self.all_pieces[player_index] ^= 1u64 << remove_sq;
        self.occupied ^= 1u64 << remove_sq;
    }

    fn _place_piece(&mut self, place_sq: usize, piece_type: BoardPiece) {   
        // Update Zobrist
        let add_piece_type = piece_type_zobrist(piece_type);
        self.zobrist_hash ^= ZOBRIST_TABLE_MAP[add_piece_type][place_sq];

        let player_index = self.player_index(piece_player(piece_type));

        match piece_type {
            BoardPiece::WPAWN | BoardPiece::BPAWN => {
                self.pawns[player_index] ^= 1u64 << place_sq;
            },
            BoardPiece::WBISHOP | BoardPiece::BBISHOP => {
                self.bishops[player_index] ^= 1u64 << place_sq;
            },
            BoardPiece::WKNIGHT | BoardPiece::BKNIGHT => {
                self.knights[player_index] ^= 1u64 << place_sq;
            },
            BoardPiece::WROOK | BoardPiece::BROOK => {
                self.rooks[player_index] ^= 1u64 << place_sq;
            },
            BoardPiece::WQUEEN | BoardPiece::BQUEEN => {
                self.queens[player_index] ^= 1u64 << place_sq;
            },
            BoardPiece::WKING | BoardPiece::BKING=> {
                self.kings[player_index] ^= 1u64 << place_sq;
            },
            BoardPiece::NONE => {
                return;
            },
        }

        self.mailbox[place_sq] = piece_type;
        self.all_pieces[player_index] ^= 1u64 << place_sq;
        self.occupied ^= 1u64 << place_sq;
    }

    // Used Prior / After Execute Move/ Undo
    #[inline(always)]
    fn zobrist_xor(&mut self) {
        self.zobrist_hash ^= ZOBRIST_SIDE_TO_MOVE[active_player_zobrist(self.active_player)];
        self.zobrist_hash ^= ZOBRIST_EN_PASSANT[en_passant_zobrist(self.en_passant)];
        self.zobrist_hash ^= ZOBRIST_CASTLING[self.castling_rights as usize];
    }

    #[inline(always)]
    fn get_normalized_king_state(king_sq: u8, is_black: bool) -> (u8, bool) {
        // 1. If it's a black king, swap it to a white "side to move" king via vertical flip
        let k_sq = if is_black { king_sq ^ 63 } else { king_sq };
        
        // 2. Resolve horizontal wing mirroring (Files E-H map to A-D)
        let is_mirrored = (k_sq % 8) >= 4;
        let lookup_sq = if is_mirrored { k_sq ^ 7 } else { k_sq };
        
        (KING_BUCKET_MAP[lookup_sq as usize], is_mirrored)
    }

    #[inline(always)]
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
        // XOR the current State for Castle, En Passant and Side to Move
        self.zobrist_xor();

        // Remove the Capture Square
        let remove_piece = self.mailbox[move_command.capture_sq as usize];

        // Clear the Previous En Passant
        self.en_passant = 64;

        // Update Castling
        match move_command.start_sq {
            4  => self.castling_rights &= !(WHITE_KINGSIDE | WHITE_QUEENSIDE),
            60 => self.castling_rights &= !(BLACK_KINGSIDE | BLACK_QUEENSIDE),
            7  => self.castling_rights &= !WHITE_KINGSIDE,
            0  => self.castling_rights &= !WHITE_QUEENSIDE,
            63 => self.castling_rights &= !BLACK_KINGSIDE,
            56 => self.castling_rights &= !BLACK_QUEENSIDE,
            _ => {}
        }
        match move_command.end_sq {
            7  => self.castling_rights &= !WHITE_KINGSIDE,
            0  => self.castling_rights &= !WHITE_QUEENSIDE,
            63 => self.castling_rights &= !BLACK_KINGSIDE,
            56 => self.castling_rights &= !BLACK_QUEENSIDE,
            _ => {}
        }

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
                self._remove_piece(move_command.capture_sq as usize);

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

        // XOR in current state for Castle, En Passant and Side to Move
        self.zobrist_xor();

        remove_piece
    }

    // Undo Move
    pub fn unexecute_move(&mut self, undo_move_cmd: UndoMove) {
        // XOR the current State for Castle, En Passant and Side to Move
        self.zobrist_xor();

        // Swap Active
        self.active_player = self.opponent_player();
        
        // Undo Move
        match undo_move_cmd.move_type {
            MoveFlag::MOVE | MoveFlag::CAPTURE | MoveFlag::PAWNOPENMOVE | MoveFlag::ENPASSANT => {
                let undo_command = ForwardMove { 
                    start_sq: undo_move_cmd.end_sq, 
                    end_sq: undo_move_cmd.start_sq, 
                    capture_sq: undo_move_cmd.start_sq,
                    move_type: MoveFlag::MOVE, 
                    pv_score: 0,
                };
                self._move_piece(undo_command);
          
            },
            MoveFlag::KINGSIDECASTLE => {
                match self.active_player {
                    Side::WHITE => {
                        let king_move_cmd = ForwardMove { 
                            start_sq: 6, end_sq: 4, capture_sq: 4, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(king_move_cmd);

                        let rook_move_cmd = ForwardMove { 
                            start_sq: 5, end_sq: 7, capture_sq: 7, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(rook_move_cmd);
                    },
                    Side::BLACK => {
                        let king_move_cmd = ForwardMove { 
                            start_sq: 62, end_sq: 60, capture_sq: 60, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(king_move_cmd);

                        let rook_move_cmd = ForwardMove { 
                            start_sq: 61, end_sq: 63, capture_sq: 63, move_type: MoveFlag::MOVE, pv_score: 0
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
                            start_sq: 2, end_sq: 4, capture_sq: 4, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(king_move_cmd);

                        let rook_move_cmd = ForwardMove { 
                            start_sq: 3, end_sq: 0, capture_sq: 0, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(rook_move_cmd);
                    },
                    Side::BLACK => {
                        let king_move_cmd = ForwardMove { 
                            start_sq: 58, end_sq: 60, capture_sq: 60, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(king_move_cmd);

                        let rook_move_cmd = ForwardMove { 
                            start_sq: 59, end_sq: 56, capture_sq: 56, move_type: MoveFlag::MOVE, pv_score: 0
                        };
                        self._move_piece(rook_move_cmd);
                    },
                    Side::NONE => {},
                }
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
            },
            MoveFlag::NULL => {},
        }

        // Restore Captured Piece
        self._place_piece(undo_move_cmd.capture_sq as usize, undo_move_cmd.captured_piece);

        // Restore En Passant
        self.en_passant = undo_move_cmd.prev_en_passant;
        self.castling_rights = undo_move_cmd.prev_castle_rights;

        // XOR in current state for Castle, En Passant and Side to Move
        self.zobrist_xor();
    }

    #[inline(always)]
    pub fn null_move_accumulator(&mut self, accumulators: &mut AccumulatorHistory) {
        let curr_ply = self.ply;
        let prev_ply = curr_ply - 1; 

        let (left, right) = accumulators.moves.split_at_mut(curr_ply);
        let prev_frame = &left[prev_ply];
        let curr_frame = &mut right[0];

        curr_frame.white.copy_from_slice(&prev_frame.white);
        curr_frame.black.copy_from_slice(&prev_frame.black);
    }

    /// Evaluates the 512 -> 16 -> 1 L1-resident tactical capture volatility gate.
    /// `input` is the perspective-concatenated ClippedReLU accumulator [0..=128] (scale 128).
    /// Returns the raw logit scaled by 1024 (`> 0` means P(noisy) > 0.50).
    #[inline]
    pub fn forward_logit(&self, buffer: &NnueInferenceBuffer) -> i32 {
        let l2_inputs = &buffer.l2_inputs;
        let l1_weights = &self.l1_classifier.l1_weights;
        let l1_biases = &self.l1_classifier.l1_biases;

        let mut hidden = [0i32; 16];

        // Hidden Layer 1: 512 -> 16 (scale 128 * scale 32 = scale 4096 -> >> 7 -> scale 32)
        for neuron in 0..16 {
            let weights = &l1_weights[neuron];
            let mut sum = l1_biases[neuron];

            for i in 0..512 {
                sum += (l2_inputs[i] as i32) * (weights[i] as i32);
            }

            // ClippedReLU [0.0, 1.0] quantized to [0, 32]
            hidden[neuron] = (sum >> 7).clamp(0, 32);
        }

        // Output Layer: 16 -> 1 (scale 32 * scale 32 = scale 1024)
        let output_weights = &self.l1_classifier.output_weights;
        let mut logit = self.l1_classifier.output_bias;

        for i in 0..16 {
            logit += hidden[i] * (output_weights[i] as i32);
        }

        logit
    }

    // Create from Scratch
    pub fn create_accumulator_from_scratch(&mut self, accumulators: &mut AccumulatorHistory) {
        // 1. Retrieve raw bitboard king squares for coordinate mapping references
        let w_king_sq = self.kings[Side::WHITE as usize].trailing_zeros() as u8;
        let b_king_sq = self.kings[Side::BLACK as usize].trailing_zeros() as u8;
        
        // Grab current accumulator frame using explicit slice indexing
        let current_frame = &mut accumulators.moves[self.ply];
        let target_white: &mut [i16; 512] = &mut current_frame.white;
        let target_black: &mut [i16; 512] = &mut current_frame.black;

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
        let raw_rights = self.castling_rights & 0x0F;

        // Horizontal king-file mirroring flags (true when king is on files E, F, G, H)
        let mirror_w = ((w_king_sq & 7) >= 4) as u8;
        let mirror_b = (((b_king_sq ^ 63) & 7) >= 4) as u8;

        // Branchless bit-swap for White's K/Q bits (0 <-> 1) when mirror_w == 1
        let w_diff = ((raw_rights ^ (raw_rights >> 1)) & 0b0001) * mirror_w;
        let mirrored_w_part = raw_rights ^ (w_diff | (w_diff << 1));

        // Branchless bit-swap for Black's k/q bits (2 <-> 3) when mirror_b == 1
        let b_diff = ((mirrored_w_part ^ (mirrored_w_part >> 1)) & 0b0100) * mirror_b;
        let mirrored_rights = mirrored_w_part ^ (b_diff | (b_diff << 1));

        // White Perspective Castling Loop (bits 0..3 = [wK, wQ, bK, bQ])
        let mut w_rights = mirrored_rights;
        while w_rights != 0 && w_count < 35 {
            let offset = w_rights.trailing_zeros() as usize;
            white_indices[w_count] = CASTLING_BASE + offset;
            w_count += 1;
            w_rights &= w_rights - 1;
        }

        // Black Perspective Castling Loop (swap low/high 2-bit pairs -> [bK, bQ, wK, wQ])
        let mut b_rights = ((mirrored_rights >> 2) | (mirrored_rights << 2)) & 0x0F;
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

    pub fn evaluate(&mut self, accumulators: &AccumulatorHistory, buffer: &mut NnueInferenceBuffer) -> i16 {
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
    pub fn make_move_with_accumulator(
        &mut self,
        mv: ForwardMove,
        prev_castle_rights: u8,
        accumulators: &mut AccumulatorHistory,
    ) -> BoardPiece {
        let move_piece = self.mailbox[mv.start_sq as usize];

        let curr_ply = self.ply;
        let prev_ply = curr_ply - 1;

        let w_king_sq = self.kings[Side::WHITE as usize].trailing_zeros() as u8;
        let b_king_sq = self.kings[Side::BLACK as usize].trailing_zeros() as u8;
        let moving_side = piece_player(move_piece);

        // 2. Resolve target piece (handles promotions)
        let added_piece = match mv.move_type {
            MoveFlag::PROMOTIONQUEEN  => if moving_side == Side::WHITE { BoardPiece::WQUEEN }  else { BoardPiece::BQUEEN },
            MoveFlag::PROMOTIONROOK   => if moving_side == Side::WHITE { BoardPiece::WROOK }   else { BoardPiece::BROOK },
            MoveFlag::PROMOTIONBISHOP => if moving_side == Side::WHITE { BoardPiece::WBISHOP } else { BoardPiece::BBISHOP },
            MoveFlag::PROMOTIONKNIGHT => if moving_side == Side::WHITE { BoardPiece::WKNIGHT } else { BoardPiece::BKNIGHT },
            _ => move_piece,
        };

        // 3. Capture pre-move target piece before execute_move mutates the mailbox
        let captured_sq = mv.capture_sq;
        let captured_piece = self.mailbox[captured_sq as usize];

        // 4. Execute move so self.castle_rights() is updated by the board's single source of truth
        let exec_captured = self.execute_move(mv);

        // 5. Fused Copy + Moving Piece Delta (saves 1 full 1KB memory pass per node)
        let (left, right) = accumulators.moves.split_at_mut(curr_ply);
        let prev_acc = &left[prev_ply];
        let curr_acc = &mut right[0];

        let curr_white = &mut curr_acc.white;
        let curr_black = &mut curr_acc.black;
        let prev_white = &prev_acc.white;
        let prev_black = &prev_acc.black;

        let weights = &self.nnue_network.l1_weights;

        let w_rem = &weights[get_feature_index(w_king_sq, move_piece, mv.start_sq, false)];
        let w_add = &weights[get_feature_index(w_king_sq, added_piece, mv.end_sq, false)];
        for i in 0..256 {
            curr_white[i] = prev_white[i].wrapping_add(w_add[i]).wrapping_sub(w_rem[i]);
        }

        let b_rem = &weights[get_feature_index(b_king_sq, move_piece, mv.start_sq, true)];
        let b_add = &weights[get_feature_index(b_king_sq, added_piece, mv.end_sq, true)];
        for i in 0..256 {
            curr_black[i] = prev_black[i].wrapping_add(b_add[i]).wrapping_sub(b_rem[i]);
        }

        // 6. Subtract captured piece from both perspectives (fused NEON SIMD loop)
        if captured_piece != BoardPiece::NONE {
            let w_cap = &weights[get_feature_index(w_king_sq, captured_piece, captured_sq, false)];
            let b_cap = &weights[get_feature_index(b_king_sq, captured_piece, captured_sq, true)];

            for i in 0..256 {
                curr_white[i] = curr_white[i].wrapping_sub(w_cap[i]);
                curr_black[i] = curr_black[i].wrapping_sub(b_cap[i]);
            }
        }

        // 7. Subtract lost castling-right features (with horizontal mirroring & Us/Them swap)
        let raw_lost = (prev_castle_rights & !self.castle_rights()) & 0x0F;
        if raw_lost != 0 {
            let mirror_w = ((w_king_sq & 7) >= 4) as u8;
            let mirror_b = (((b_king_sq ^ 63) & 7) >= 4) as u8;

            let w_diff = ((raw_lost ^ (raw_lost >> 1)) & 0b0001) * mirror_w;
            let m_w = raw_lost ^ (w_diff | (w_diff << 1));

            let b_diff = ((m_w ^ (m_w >> 1)) & 0b0100) * mirror_b;
            let mirrored_lost = m_w ^ (b_diff | (b_diff << 1));

            let mut w_lost = mirrored_lost;
            while w_lost != 0 {
                let row = &weights[CASTLING_BASE + (w_lost.trailing_zeros() as usize)];
                for i in 0..256 {
                    curr_white[i] = curr_white[i].wrapping_sub(row[i]);
                }
                w_lost &= w_lost - 1;
            }

            let mut b_lost = ((mirrored_lost >> 2) | (mirrored_lost << 2)) & 0x0F;
            while b_lost != 0 {
                let row = &weights[CASTLING_BASE + (b_lost.trailing_zeros() as usize)];
                for i in 0..256 {
                    curr_black[i] = curr_black[i].wrapping_sub(row[i]);
                }
                b_lost &= b_lost - 1;
            }
        }

        exec_captured
    }

    #[inline]
    pub fn unmake_move(&mut self) {
        // Safe development check: verifies we never unroll past the root.
        // It disappears completely in --release mode, leaving zero runtime overhead.
        debug_assert!(self.ply > 0, "Catastrophic: Attempted to unmake_move at root ply 0!");

        self.ply -= 1;
    }

    #[inline(always)]
    pub fn has_non_pawn_material_for_active_side(&self) -> bool {
        let side = self.active_player as usize;
        (self.knights[side] | self.bishops[side] | self.rooks[side] | self.queens[side]) != 0
    }

    #[inline(always)]
    pub fn total_piece_count(&self) -> u8 {
        let all_pieces_mask = self.all_pieces[0] | self.all_pieces[1];
        all_pieces_mask.count_ones() as u8
    }

    #[inline]
    pub fn increment_ply(&mut self) {
        self.ply += 1;
    }

    /// Pulls the least valuable piece out of the attacker pool for `stm` (0 = White, 1 = Black).
    /// Lightweight version for move ordering: skips pin masks and king check-legality simulations.
    #[inline]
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
        let mut leapers = 0u64;
        let target_bb = 1u64 << target_sq;

        // 1. Knights & Kings (Standard Lookups)
        leapers |= KNIGHT_ATTACKS[target_sq as usize] & (self.knights[0] | self.knights[1]);
        leapers |= KING_ATTACKS[target_sq as usize] & (self.kings[0] | self.kings[1]);

         // 2. Pawns (Branchless - STM Perspective)
    
        // --- White Pawns ---
        // White Pawn attacks left
        leapers |= (((self.pawns[0] & NOT_A_FILE) << 9) & target_bb) >> 9;
        // White Pawn attacks right
        leapers |= (((self.pawns[0] & NOT_H_FILE) << 7) & target_bb) >> 7;

        // --- Black Pawns ---
        // Black Pawn attacks left
        leapers |= (((self.pawns[1] & NOT_H_FILE) >> 7) & target_bb) << 7;
        // Black Pawn attacks right
        leapers |= (((self.pawns[1] & NOT_A_FILE) >> 9) & target_bb) << 9;

        leapers
    }

    /// Generates sliding attacks on the fly using your engine's ray paths.
    fn get_slider_attackers(&self, target_sq: u8, occupied: u64) -> u64 {
        let mut attackers = 0u64;

        // Bishop-like attacks (Bishops and Queens from both sides)
        let bishop_rays = bishop_attack_paths(target_sq, occupied);
        let diagonal_pieces = self.bishops[0] | self.bishops[1] | self.queens[0] | self.queens[1];
        attackers |= bishop_rays & diagonal_pieces;

        // Rook-like attacks (Rooks and Queens from both sides)
        let rook_rays = rook_attack_paths(target_sq, occupied);
        let orthogonal_pieces = self.rooks[0] | self.rooks[1] | self.queens[0] | self.queens[1];
        attackers |= rook_rays & orthogonal_pieces;

        attackers
    }

    // Used for Move Ordering Heuristic (matches `chess_board.see(start_sq, target_sq, attacker_val, victim_val)`)
    pub fn see(&self, start_sq: u8, target_sq: u8, attacker_val: i16, victim_val: i16) -> i16 {
        let stm = self.player_index(self.active_player);

        let mut capture_gain = [0i16; 32];
        let mut depth = 0;

        capture_gain[depth] = victim_val;
        let mut current_piece_value = attacker_val;

        // 1. Initial State Sandbox
        let from_bb = 1u64 << start_sq;
        let target_bb = 1u64 << target_sq;

        let mut live_pieces = (self.all_pieces[0] | self.all_pieces[1]) & !from_bb & !target_bb;
        let mut occupancy = live_pieces | target_bb;

        // 2. Initial Attack Pool Construction (reusing existing helpers)
        let mut attackers_pool = (self.get_leaper_attacks_to(target_sq)
            | self.get_slider_attackers(target_sq, occupancy))
            & live_pieces;

        let mut loop_stm = 1 - stm;

        // 3. Recapture Simulation Loop
        while attackers_pool != 0 {
            let (attacker_sq, attacker_piece) = self.get_least_valuable_attacker(attackers_pool, loop_stm);
            if attacker_piece == BoardPiece::NONE {
                break;
            }

            depth += 1;
            capture_gain[depth] = current_piece_value - capture_gain[depth - 1];

            // Stand-pat pruning: if losing the current piece still leaves us ahead, stop
            if (-capture_gain[depth - 1]).max(capture_gain[depth]) < 0 {
                break;
            }

            // Remove attacker from occupancy & live pieces, then uncover X-ray sliders via existing helper
            let attacker_bb = 1u64 << attacker_sq;
            live_pieces &= !attacker_bb;
            occupancy ^= attacker_bb;

            attackers_pool = (attackers_pool | self.get_slider_attackers(target_sq, occupancy)) & live_pieces;

            current_piece_value = piece_value(attacker_piece);
            loop_stm = 1 - loop_stm;
        }

        // 4. Negamax Backup
        while depth > 1 {
            depth -= 1;
            capture_gain[depth - 1] = -((-capture_gain[depth - 1]).max(capture_gain[depth]));
        }

        capture_gain[0]
    }

    #[inline]
    pub fn see_move(&self, forward_move: ForwardMove) -> i16 {
        let attacker_piece = self.mailbox[forward_move.start_sq as usize];
        let victim_piece = if forward_move.move_type == MoveFlag::ENPASSANT {
            BoardPiece::WPAWN
        } else {
            self.mailbox[forward_move.end_sq as usize]
        };

        self.see(
            forward_move.start_sq,
            forward_move.end_sq,
            piece_value(attacker_piece),
            piece_value(victim_piece),
        )
    }

    /// Pure material evaluation from the side-to-move's perspective (100/300/300/500/900).
    #[inline]
    pub fn material_eval(&self) -> i16 {
        let stm_idx = self.player_index(self.active_player);
        let opp_idx = 1 - stm_idx;

        let mut score: i16 = 0;

        let mut stm_occ = self.all_pieces[stm_idx] & !self.kings[stm_idx];
        while stm_occ != 0 {
            let sq = stm_occ.trailing_zeros() as usize;
            score += piece_value(self.mailbox[sq]);
            stm_occ &= stm_occ - 1;
        }

        let mut opp_occ = self.all_pieces[opp_idx] & !self.kings[opp_idx];
        while opp_occ != 0 {
            let sq = opp_occ.trailing_zeros() as usize;
            score -= piece_value(self.mailbox[sq]);
            opp_occ &= opp_occ - 1;
        }

        score
    }

    pub fn gives_check(&self, m: ForwardMove) -> bool {
        let stm = self.player_index(self.active_player);
        let opp = stm ^ 1;
        let opp_king_sq = self.kings[opp].trailing_zeros() as u8;

        let from_bb = 1u64 << m.start_sq;
        let to_bb = 1u64 << m.end_sq;

        let moving_piece = match m.move_type {
            MoveFlag::PROMOTIONQUEEN => BoardPiece::WQUEEN,
            MoveFlag::PROMOTIONROOK => BoardPiece::WROOK,
            MoveFlag::PROMOTIONBISHOP => BoardPiece::WBISHOP,
            MoveFlag::PROMOTIONKNIGHT => BoardPiece::WKNIGHT,
            _ => self.mailbox_piece(m.start_sq),
        };

        // 1. Update occupancy (including en-passant capture and castling rook)
        let mut occ = (self.occupied ^ from_bb) | to_bb;
        match m.move_type {
            MoveFlag::ENPASSANT => occ ^= 1u64 << m.capture_sq,
            MoveFlag::KINGSIDECASTLE => occ ^= (1u64 << (m.start_sq + 3)) | (1u64 << (m.start_sq + 1)),
            MoveFlag::QUEENSIDECASTLE => occ ^= (1u64 << (m.start_sq - 4)) | (1u64 << (m.start_sq - 1)),
            _ => {}
        }

        // 2. Non-slider direct checks (Pawns & Knights only)
        let non_slider_check = match moving_piece.to_victim_type() {
            0 => {
                let attacks = if stm == 0 {
                    ((to_bb << 7) & NOT_H_FILE) | ((to_bb << 9) & NOT_A_FILE)
                } else {
                    ((to_bb >> 9) & NOT_H_FILE) | ((to_bb >> 7) & NOT_A_FILE)
                };
                (attacks & self.kings[opp]) != 0
            }
            1 => (KNIGHT_ATTACKS[m.end_sq as usize] & self.kings[opp]) != 0,
            _ => false,
        };

        // 3. All slider checks (direct, discovered, promotions, AND castling rook checks!)
        let our_rooks_queens = self.rooks[stm] | self.queens[stm];
        let our_bishops_queens = self.bishops[stm] | self.queens[stm];

        non_slider_check
            || (rook_attack_paths(opp_king_sq, occ) & our_rooks_queens) != 0
            || (bishop_attack_paths(opp_king_sq, occ) & our_bishops_queens) != 0
    }
}
