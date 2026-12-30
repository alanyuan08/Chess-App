use crate::move_command::*;
use crate::chess_board::*;
use arrayvec::ArrayVec;

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum MoveGenMode {
    All,          // Standard full generation (if needed)
    OnlyTactical, // Captures + Queen promotions
    OnlyQuiets,   // Quiet moves + under-promotions (skips captures!)
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Stage {
    TTMove,
    PVMove,
    GenCaptures,
    YieldCaptures,
    Killer0,
    Killer1,
    GenQuiets,
    YieldQuiets,
    Done,
}

pub struct MovePicker {
    stage: Stage,
    moves: ArrayVec<ForwardMove, 256>,
    idx: usize,
    tt_move: ForwardMove,
    pv_move: ForwardMove,
    k0: ForwardMove,
    k1: ForwardMove,
    only_tactical: bool,
}

impl MovePicker {
    pub fn new(
        tt_move: ForwardMove,
        pv_move_hint: ForwardMove,
        ply_idx: i16,
        killer_move_table: &[[ForwardMove; 2]; 64],
        only_tactical: bool,
    ) -> Self {
        let p = (ply_idx as usize) & 63;
        let k0 = if only_tactical { ForwardMove::NULL_MOVE } else { killer_move_table[p][0] };
        let k1 = if only_tactical { ForwardMove::NULL_MOVE } else { killer_move_table[p][1] };

        Self {
            stage: Stage::TTMove,
            moves: ArrayVec::new(),
            idx: 0,
            tt_move,
            pv_move: pv_move_hint,
            k0,
            k1,
            only_tactical,
        }
    }

    pub fn next(
        &mut self,
        board: &ChessBoard,
        butterfly_history: &[[[i16; 64]; 64]; 2],
        capture_history: &[[[i16; 13]; 64]; 13],
        cont_1ply: &[[i16; 64]; 13],
        cont_2ply: &[[i16; 64]; 13],
    ) -> Option<ForwardMove> {
        loop {
            match self.stage {
                // Stage 0: Try TT move immediately with ZERO move generation!
                Stage::TTMove => {
                    self.stage = Stage::PVMove;
                    if self.tt_move.move_type != MoveFlag::NULL
                        && (!self.only_tactical || !self.tt_move.is_quiet())
                        && board.is_pseudo_legal(self.tt_move)
                    {
                        return Some(self.tt_move);
                    }
                }

                // Stage 1: Try PV hint next (if distinct from TT move)
                Stage::PVMove => {
                    self.stage = Stage::GenCaptures;
                    if self.pv_move.move_type != MoveFlag::NULL
                        && self.pv_move != self.tt_move
                        && (!self.only_tactical || !self.pv_move.is_quiet())
                        && board.is_pseudo_legal(self.pv_move)
                    {
                        return Some(self.pv_move);
                    }
                }

                // Stage 2: Generate & score captures ONLY
                Stage::GenCaptures => {
                    self.stage = Stage::YieldCaptures;
                    self.idx = 0;
                    board.generate_stage_moves(
                        &mut self.moves,
                        MoveGenMode::OnlyTactical,
                        butterfly_history,
                        capture_history,
                        cont_1ply,
                        cont_2ply,
                    );
                }

                // Stage 3: Selection-sort best remaining capture
                Stage::YieldCaptures => {
                    while let Some(mv) = self.pick_best_next() {
                        if mv == self.tt_move || mv == self.pv_move {
                            continue; // Already searched in Stage 0/1
                        }
                        return Some(mv);
                    }
                    self.stage = if self.only_tactical { Stage::Done } else { Stage::Killer0 };
                }

                // Stage 4: Try Killer 0 before generating quiet moves
                Stage::Killer0 => {
                    self.stage = Stage::Killer1;
                    if self.k0.move_type != MoveFlag::NULL
                        && self.k0 != self.tt_move
                        && self.k0 != self.pv_move
                        && self.k0.is_quiet()
                        && board.is_pseudo_legal(self.k0)
                    {
                        return Some(self.k0);
                    }
                }

                // Stage 5: Try Killer 1 before generating quiet moves
                Stage::Killer1 => {
                    self.stage = Stage::GenQuiets;
                    if self.k1.move_type != MoveFlag::NULL
                        && self.k1 != self.tt_move
                        && self.k1 != self.pv_move
                        && self.k1 != self.k0
                        && self.k1.is_quiet()
                        && board.is_pseudo_legal(self.k1)
                    {
                        return Some(self.k1);
                    }
                }

                // Stage 6: Generate & score quiet moves ONLY (captures already done!)
                Stage::GenQuiets => {
                    self.stage = Stage::YieldQuiets;
                    self.moves.clear();
                    self.idx = 0;
                    board.generate_stage_moves(
                        &mut self.moves,
                        MoveGenMode::OnlyQuiets,
                        butterfly_history,
                        capture_history,
                        cont_1ply,
                        cont_2ply,
                    );
                }

                // Stage 7: Selection-sort best remaining quiet move
                Stage::YieldQuiets => {
                    while let Some(mv) = self.pick_best_next() {
                        if mv == self.tt_move
                            || mv == self.pv_move
                            || mv == self.k0
                            || mv == self.k1
                        {
                            continue; // Already searched in earlier stages
                        }
                        return Some(mv);
                    }
                    self.stage = Stage::Done;
                }

                Stage::Done => return None,
            }
        }
    }

    /// Iterative selection sort (matches your existing strategy—O(N) when cutting off early!)
    fn pick_best_next(&mut self) -> Option<ForwardMove> {
        let len = self.moves.len();
        if self.idx >= len {
            return None;
        }

        let mut best_i = self.idx;
        let mut best_score = unsafe { self.moves.get_unchecked(best_i).pv_score };

        for i in (self.idx + 1)..len {
            let score = unsafe { self.moves.get_unchecked(i).pv_score };
            if score > best_score {
                best_score = score;
                best_i = i;
            }
        }

        self.moves.swap(self.idx, best_i);
        let chosen = unsafe { *self.moves.get_unchecked(self.idx) };
        self.idx += 1;
        Some(chosen)
    }

    pub fn new_qsearch(tt_move: ForwardMove, only_tactical: bool) -> Self {
        Self {
            stage: Stage::TTMove,
            moves: ArrayVec::new(),
            idx: 0,
            tt_move,
            pv_move: ForwardMove::NULL_MOVE,
            k0: ForwardMove::NULL_MOVE, // Skip main-search killers in q-search
            k1: ForwardMove::NULL_MOVE,
            only_tactical,
        }
    }

    pub fn next_qsearch(
        &mut self,
        board: &ChessBoard,
        capture_history: &[[[i16; 13]; 64]; 13],
    ) -> Option<ForwardMove> {
        loop {
            match self.stage {
                Stage::TTMove => {
                    self.stage = Stage::GenCaptures;
                    if self.tt_move.move_type != MoveFlag::NULL
                        && (!self.only_tactical || !self.tt_move.is_quiet())
                        && board.is_pseudo_legal(self.tt_move)
                    {
                        return Some(self.tt_move);
                    }
                }

                Stage::GenCaptures => {
                    self.stage = Stage::YieldCaptures;
                    self.idx = 0;
                    board.generate_qsearch_moves(
                        &mut self.moves,
                        MoveGenMode::OnlyTactical,
                        capture_history,
                    );
                }

                Stage::YieldCaptures => {
                    while let Some(mv) = self.pick_best_next() {
                        if mv == self.tt_move {
                            continue;
                        }
                        return Some(mv);
                    }
                    self.stage = if self.only_tactical { Stage::Done } else { Stage::GenQuiets };
                }

                Stage::GenQuiets => {
                    self.stage = Stage::YieldQuiets;
                    self.moves.clear();
                    self.idx = 0;
                    board.generate_qsearch_moves(
                        &mut self.moves,
                        MoveGenMode::OnlyQuiets,
                        capture_history,
                    );
                }

                Stage::YieldQuiets => {
                    while let Some(mv) = self.pick_best_next() {
                        if mv == self.tt_move {
                            continue;
                        }
                        return Some(mv);
                    }
                    self.stage = Stage::Done;
                }

                _ => return None,
            }
        }
    }
}