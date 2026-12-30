#[derive(Debug, Clone, Copy)]
#[repr(C)] // 6 Bytes
pub struct ForwardMove {
    pub pv_score: i16,       // 2 Byte
    pub start_sq: u8,        // 1 Byte
    pub end_sq: u8,          // 1 Byte
    pub capture_sq: u8,       // 1 Byte
    pub move_type: MoveFlag, // 1 Byte
}

// Packs the move into a single u16 for the Transposition Table
impl ForwardMove {
    pub const NULL_MOVE: Self = ForwardMove {
        start_sq: 0,
        end_sq: 0,
        capture_sq: 0,
        move_type: MoveFlag::NULL,
        pv_score: 0,
    };

    pub fn is_quiet(&self) -> bool {
        matches!(
            self.move_type,
            MoveFlag::MOVE
                | MoveFlag::PAWNOPENMOVE
                | MoveFlag::QUEENSIDECASTLE
                | MoveFlag::KINGSIDECASTLE
        )
    }

    pub fn is_capture(&self) -> bool {
        matches!(
            self.move_type,
            MoveFlag::ENPASSANT
                | MoveFlag::CAPTURE
        )
    }
}

// Custom PartialEq to exclude pv_score from equality checks
impl PartialEq for ForwardMove {
    fn eq(&self, other: &Self) -> bool {
        self.start_sq == other.start_sq 
            && self.end_sq == other.end_sq 
            && self.move_type == other.move_type
            && self.capture_sq == other.capture_sq
    }
}

impl Eq for ForwardMove {}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccState {
    Clean = 0,
    Dirty = 1,
    NeedsRefresh = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct DualAccState(u8); // Bits 0..2 = White, Bits 2..4 = Black

impl DualAccState {
    pub const CLEAN: Self = Self::new(AccState::Clean, AccState::Clean);
    pub const DIRTY: Self = Self::new(AccState::Dirty, AccState::Dirty);

    #[inline(always)]
    pub const fn new(white: AccState, black: AccState) -> Self {
        Self((white as u8) | ((black as u8) << 2))
    }

    #[inline(always)]
    pub const fn white(self) -> AccState {
        match self.0 & 0b11 {
            0 => AccState::Clean,
            1 => AccState::Dirty,
            _ => AccState::NeedsRefresh,
        }
    }

    #[inline(always)]
    pub const fn black(self) -> AccState {
        match (self.0 >> 2) & 0b11 {
            0 => AccState::Clean,
            1 => AccState::Dirty,
            _ => AccState::NeedsRefresh,
        }
    }

    #[inline(always)]
    pub const fn with_white(self, white: AccState) -> Self {
        Self((self.0 & !0b0011) | (white as u8))
    }

    #[inline(always)]
    pub const fn with_black(self, black: AccState) -> Self {
        Self((self.0 & !0b1100) | ((black as u8) << 2))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)] // Exact 16 bytes (register-sized!)
pub struct UndoMove {
    pub prev_zobrist_hash: u64,
    pub start_sq: u8,
    pub end_sq: u8,

    pub capture_sq: u8,
    pub prev_castle_rights: u8,
    pub prev_en_passant: u8,

    pub packed_move_cap: u8,
    pub moved_piece: BoardPiece,
    pub acc_state: DualAccState,
}

impl UndoMove {
    pub const NULL_UNDO_MOVE: Self = UndoMove {
        prev_zobrist_hash: 0,
        start_sq: 0,
        end_sq: 0,

        capture_sq: 0,
        prev_castle_rights: 0,
        prev_en_passant: 64,

        packed_move_cap: (MoveFlag::NULL as u8) | ((BoardPiece::NONE as u8) << 4),
        moved_piece: BoardPiece::NONE,
        acc_state: DualAccState::CLEAN,
    };

    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        prev_zobrist_hash: u64,
        start_sq: u8,
        end_sq: u8,
        capture_sq: u8,
        prev_castle_rights: u8,
        prev_en_passant: u8,
        move_type: MoveFlag,
        captured_piece: BoardPiece,
        moved_piece: BoardPiece,
        acc_state: DualAccState,
    ) -> Self {
        Self {
            prev_zobrist_hash,
            start_sq,
            end_sq,
            capture_sq,
            prev_castle_rights,
            prev_en_passant,
            packed_move_cap: (move_type as u8 & 0x0F) | ((captured_piece as u8) << 4),
            moved_piece,
            acc_state,
        }
    }

    pub const fn acc_state(&self) -> DualAccState {
        self.acc_state
    }

    pub const fn move_type(&self) -> MoveFlag {
        // SAFETY: Lower 4 bits of `packed_move_cap` are constructed from a valid `MoveFlag`.
        unsafe { core::mem::transmute(self.packed_move_cap & 0x0F) }
    }

    pub const fn captured_piece(&self) -> BoardPiece {
        // SAFETY: Upper 4 bits of `packed_move_cap` are constructed from a valid `BoardPiece`.
        unsafe { core::mem::transmute((self.packed_move_cap >> 4) & 0x0F) }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(u8)]
pub enum MoveFlag {
    MOVE = 0,
    PAWNOPENMOVE = 1,
    QUEENSIDECASTLE = 2,
    KINGSIDECASTLE = 3,
    ENPASSANT = 4,
    CAPTURE = 5,
    NULL = 6,

    PROMOTIONQUEEN = 7,
    PROMOTIONROOK = 8,
    PROMOTIONBISHOP = 9,
    PROMOTIONKNIGHT = 10,
}

pub fn promotion_bonus(forward_move: ForwardMove) -> i16 {
    match forward_move.move_type {
        MoveFlag::PROMOTIONQUEEN => 900,
        MoveFlag::PROMOTIONROOK => 500,
        MoveFlag::PROMOTIONBISHOP | MoveFlag::PROMOTIONKNIGHT => 300,
        _ => 0,
    }
}

pub fn white_promotion_piece(promotion_flag: MoveFlag) -> BoardPiece {
    match promotion_flag {
        MoveFlag::PROMOTIONQUEEN => {
            BoardPiece::WQUEEN
        },
        MoveFlag::PROMOTIONROOK => {
            BoardPiece::WROOK
        },
        MoveFlag::PROMOTIONBISHOP => {
            BoardPiece::WBISHOP
        },
        MoveFlag::PROMOTIONKNIGHT => {
            BoardPiece::WKNIGHT
        },
        _ => {
            BoardPiece::NONE
        },
    }
}

pub fn black_promotion_piece(promotion_flag: MoveFlag) -> BoardPiece {
    match promotion_flag {
        MoveFlag::PROMOTIONQUEEN => {
            BoardPiece::BQUEEN
        },
        MoveFlag::PROMOTIONROOK => {
            BoardPiece::BROOK
        },
        MoveFlag::PROMOTIONBISHOP => {
            BoardPiece::BBISHOP
        },
        MoveFlag::PROMOTIONKNIGHT => {
            BoardPiece::BKNIGHT
        },
        _ => {
            BoardPiece::NONE
        },
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(u8)]
pub enum Side {
    WHITE = 0,
    BLACK = 1,
    NONE = 2,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(u8)]
pub enum BoardPiece {
    NONE = 0,

    WPAWN = 1,
    WBISHOP = 2,
    WKNIGHT = 3,
    WROOK = 4,
    WQUEEN = 5,
    WKING = 6,

    BPAWN = 7,
    BBISHOP = 8,
    BKNIGHT = 9,
    BROOK = 10,
    BQUEEN = 11,
    BKING = 12,
}

pub const TIER_BONUS: [i16; 2] = [-10_000, 10_000];

impl BoardPiece {
    /// Maps the BoardPiece enum to a 0..11 integer matching your Python layout.
    /// Panic-free optimization since we filter out NONE at call sites.
    pub fn to_nnue_type(self) -> u8 {
        (self as u8) - 1
    }

    pub fn to_victim_type(self) -> u8 {
        self.to_nnue_type() % 6
    }
}

pub const KING_BUCKET_MAP: [u8; 64] = [
    0,  1,  2,  3,    3,  2,  1,  0,
    
    4,  5,  6,  7,    7,  6,  5,  4,
    
    8,  9,  10, 11,   11, 10, 9,  8,
    
    12, 13, 14, 15,   15, 14, 13, 12,
    
    16, 17, 18, 19,   19, 18, 17, 16,
    
    20, 21, 22, 23,   23, 22, 21, 20,
    
    24, 25, 26, 27,   27, 26, 25, 24,
    
    28, 29, 30, 31,   31, 30, 29, 28
];

/// Computes the unique index [0..22528] for a piece from a specific player's perspective.
/// Returns `None` if the piece is a King, signaling that it should not be added to the features.
pub fn get_feature_index(
    king_sq: u8, 
    piece: BoardPiece, 
    piece_sq: u8, 
    is_black_active: bool
) -> usize {
    let piece_type = piece.to_nnue_type(); // 0..11 based on your PIECE_MAP

    // 1. Establish perspective baseline coordinates and handle color inversions
    let (k_sq, p_sq, b_orig_type) = if is_black_active {
        // Rotate 180 degrees vertically and invert side types for Black's perspective
        let inverted_type = (piece_type + 6) % 12;
        (king_sq ^ 56, piece_sq ^ 56, inverted_type)
    } else {
        (king_sq, piece_sq, piece_type)
    };

    // 3. Compress piece IDs into a contiguous 0..10 space
    let final_p_type = if b_orig_type < 5 {
        b_orig_type
    } else {
        b_orig_type - 1
    };

    // 4. Resolve horizontal mirroring conditions based on active King's file position
    let king_file = k_sq % 8;
    let is_mirrored = king_file >= 4;

    // Determine target lookup square for the bucket layout and piece features using branchless select
    let lookup_king_sq = if is_mirrored { k_sq ^ 7 } else { k_sq };
    let final_p_sq = if is_mirrored { p_sq ^ 7 } else { p_sq };

    // Resolve the bucket ID (0..13)
    let king_bucket = KING_BUCKET_MAP[lookup_king_sq as usize] as usize;

    // 5. Index Formula: (KingBucket * 704) + (PieceType * 64) + PieceSquare
    (king_bucket * 704) + (final_p_type as usize * 64) + (final_p_sq as usize)
}

pub fn is_pawn(piece: BoardPiece) -> bool {
    matches!(piece, BoardPiece::WPAWN | BoardPiece::BPAWN)
}

pub fn is_king(piece: BoardPiece) -> bool {
    matches!(piece, BoardPiece::WKING | BoardPiece::BKING)
}

pub fn is_none(piece: BoardPiece) -> bool {
    matches!(piece, BoardPiece::NONE)
}

pub fn piece_value(piece_type: BoardPiece) -> i16 {
    match piece_type {
        BoardPiece::WPAWN | BoardPiece::BPAWN => {
            100
        },
        BoardPiece::WBISHOP | BoardPiece::BBISHOP |
        BoardPiece::WKNIGHT | BoardPiece::BKNIGHT => {
            300
        },
        BoardPiece::WROOK | BoardPiece::BROOK => {
            500
        },
        BoardPiece::WQUEEN | BoardPiece::BQUEEN => {
            900
        },
        BoardPiece::WKING | BoardPiece::BKING => {
            20000
        },
        BoardPiece::NONE => {
            0
        },
    }
}

// 0 = White / 1 = Black
pub fn piece_player(piece_type: BoardPiece) -> usize {
    match piece_type {
        BoardPiece::WPAWN | BoardPiece::WBISHOP |
        BoardPiece::WKNIGHT | BoardPiece::WROOK |
        BoardPiece::WQUEEN | BoardPiece::WKING  => {
            0
        },
        BoardPiece::BPAWN | BoardPiece::BBISHOP |
        BoardPiece::BKNIGHT | BoardPiece::BROOK |
        BoardPiece::BQUEEN | BoardPiece::BKING  => {
            1
        },
        BoardPiece::NONE => {
            2
        },
    }
}
