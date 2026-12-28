use std::sync::atomic::{AtomicBool, Ordering};
use crate::transposition_table::*;
use crate::board_accumlator::*;
use arrayvec::ArrayVec;
use std::sync::Arc;
use std::cmp;

use crate::move_command::*;
use crate::chess_game::*;
use crate::lmr_table::*;

use crate::parser::*;
use crate::chess_board::*;
use crate::nnue_network::*;
use crate::search_command::*;

pub type PieceToHistory = [[[[i16; 64]; 13]; 64]; 13];
pub static EMPTY_CONT_HISTORY: [[i16; 64]; 13] = [[0; 64]; 13];

#[cfg_attr(target_arch = "aarch64", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(C, align(64)))]
#[derive(Clone)] 
pub struct SearchWorker  {
    transposition_table: Arc<TranspositionTable>,
    nodes_processed: usize,

    history: [UndoMove; MAX_GAME_MOVES],
    history_index: usize,

    chess_board: ChessBoard,

    traversed_positions: [u64; MAX_GAME_MOVES],
    position_stack_len: usize,

    // Tracks the move played at each search ply (None for root or null moves)
    move_stack: [(BoardPiece, usize); 64],

    killer_move_table: [[ForwardMove; 2]; 64],
    butterfly_history: [[[i16; 64]; 64]; 2],
    capture_history: [[[i16; 13]; 64]; 13],
    cont_history_1ply: Box<PieceToHistory>,
    cont_history_2ply: Box<PieceToHistory>,

    thread_id: usize,

    thread_buffer: NnueInferenceBuffer,
    board_accumulator: AccumulatorHistory,
    
    previous_score: i16,
    stop_signal: Arc<AtomicBool>,
    age: i8,
}

impl SearchWorker {
    pub fn new(
        transposition_table: Arc<TranspositionTable>,
        nnue_network: &'static NnueNetwork,
        stop_signal: Arc<AtomicBool>,
        thread_id: usize,
    ) -> Self {

        let mut board_accumulator = AccumulatorHistory::default();
        let mut chess_board = ChessBoard::new(nnue_network);
        chess_board.init_board(&mut board_accumulator);

        Self {
            history: [UndoMove::NULL_UNDO_MOVE; MAX_GAME_MOVES],
            history_index: 0,

            chess_board,
            traversed_positions: {
                [0; MAX_GAME_MOVES]
            },
            position_stack_len: 0, 

            move_stack: [(BoardPiece::NONE, 0); 64],
            
            nodes_processed: 0,
            transposition_table,

            killer_move_table: [[ForwardMove::NULL_MOVE; 2]; 64],
            butterfly_history: [[[0; 64]; 64]; 2],
            capture_history: [[[0; 13]; 64]; 13],
            cont_history_1ply: Self::alloc_zeroed_piece_to_history(),
            cont_history_2ply: Self::alloc_zeroed_piece_to_history(),

            thread_id,

            thread_buffer: NnueInferenceBuffer::default(),
            board_accumulator,
 
            previous_score: 0,
            stop_signal,
            age: 0,
        }
    }

    pub fn reset_board(&mut self, fen: &str) {
        self.history_index = 0;
        self.position_stack_len = 0;
        let _ = self.chess_board.set_fen(fen, &mut self.board_accumulator);
    }

    pub fn new_game(&mut self) {
        self.killer_move_table = [[ForwardMove::NULL_MOVE; 2]; 64];
        self.butterfly_history = [[[0; 64]; 64]; 2];
        self.capture_history = [[[0; 13]; 64]; 13];
        unsafe {
            std::ptr::write_bytes(self.cont_history_1ply.as_mut_ptr(), 0, self.cont_history_1ply.len());
            std::ptr::write_bytes(self.cont_history_2ply.as_mut_ptr(), 0, self.cont_history_2ply.len());
        }
        self.reset_board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    }

    pub fn compute_volatility_target(&mut self, fen: &str) -> i32 {
        self.position_stack_len = 0;
        self.history_index = 0;
        self.age = self.age.wrapping_add(1);

        let _ = self.chess_board.set_fen(fen, &mut self.board_accumulator);
        let static_a: i16 = self.static_eval();
        // Main NNUE value dataset mode (`cut == false`):
        // Fast zero-window scout search at exactly 55 cp [static_a + 54, static_a + 55]
        let alpha = static_a.saturating_add(54);
        let beta = static_a.saturating_add(55);
        let q_score = self.quiescence_search(alpha, beta, 0, 0).score;

        if q_score >= beta {
            1 // Volatile (>= 55 cp swing) -> reject in Python
        } else {
            0 // Safe (< 55 cp swing) -> keep in Python
        }
    }

    fn alloc_zeroed_piece_to_history() -> Box<PieceToHistory> {
        unsafe {
            let layout = std::alloc::Layout::new::<PieceToHistory>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut PieceToHistory;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }

    pub fn update_continuation_history(
        &mut self,
        ply_idx: usize,
        depth: i32,
        best_mover: BoardPiece,
        best_move: ForwardMove,
        failed_quiets: &[(ForwardMove, BoardPiece)],
    ) {
        let bonus = depth * depth;
        let best_piece = best_mover as usize;
        let best_to = best_move.end_sq as usize;

        // 1-Ply Continuation History (Countermove to opponent's last move)
        if ply_idx >= 1 {
          let (p1_mover, p1_to) = self.move_stack[ply_idx - 1];
          if p1_mover != BoardPiece::NONE {
              let table = &mut self.cont_history_1ply[p1_mover as usize][p1_to];
              Self::update_history_entry(&mut table[best_piece][best_to], bonus);
              for &(mv, mv_mover) in failed_quiets {
                  Self::update_history_entry(&mut table[mv_mover as usize][mv.end_sq as usize], -bonus);
              }
          }
      }

      if ply_idx >= 2 {
          let (p2_mover, p2_to) = self.move_stack[ply_idx - 2];
          if p2_mover != BoardPiece::NONE {
              let table = &mut self.cont_history_2ply[p2_mover as usize][p2_to];
              Self::update_history_entry(&mut table[best_piece][best_to], bonus);
              for &(mv, mv_mover) in failed_quiets {
                  Self::update_history_entry(&mut table[mv_mover as usize][mv.end_sq as usize], -bonus);
              }
          }
      }
    }

    /// Returns the combined quiet history score normalized to [-350, 350]
    /// so quiet history never outranks Killer Moves (K0 = 500, K1 = 400).
    pub fn get_quiet_history_score(
        &self,
        stm: usize,
        ply_idx: usize,
        mover: BoardPiece,
        mv: ForwardMove,
    ) -> i32 {
        let mut total = self.butterfly_history[stm][mv.start_sq as usize][mv.end_sq as usize] as i32;
        let piece = mover as usize;
        let to = mv.end_sq as usize;

        if ply_idx >= 1 {
            let (p1_mover, p1_to) = self.move_stack[ply_idx - 1];
            total += self.cont_history_1ply[p1_mover as usize][p1_to][piece][to] as i32;
        }

        if ply_idx >= 2 {
            let (p2_mover, p2_to) = self.move_stack[ply_idx - 2];
            total += self.cont_history_2ply[p2_mover as usize][p2_to][piece][to] as i32;
        }

        total / 3
    }

    fn add_history_gravity(entry: &mut i16, bonus: i32) {
        let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
        *entry += (clamped - (*entry as i32 * clamped.abs()) / MAX_HISTORY) as i16;
    }

    pub fn update_capture_history(
        &mut self,
        depth: i32,
        (piece, to_sq, victim_type): (usize, usize, usize),
        failed_captures: &[(usize, usize, usize)],
    ) {
        let bonus = (300 * depth - 250).min(1500);

        Self::add_history_gravity(
            &mut self.capture_history[piece][to_sq][victim_type],
            bonus,
        );

        for &(f_piece, f_to_sq, f_victim_type) in failed_captures {
            Self::add_history_gravity(
                &mut self.capture_history[f_piece][f_to_sq][f_victim_type],
                -bonus,
            );
        }
    }

    /// Call on `ucinewgame` (or fresh FEN setup) to reset quiet move statistics.
    pub fn clear_butterfly_history(&mut self) {
        self.butterfly_history = [[[0; 64]; 64]; 2];
    }

    pub fn age_butterfly_history(&mut self) {
        for entry in self.butterfly_history.as_flattened_mut().as_flattened_mut() {
            *entry >>= 1;
        }
    }

    fn age_capture_history(&mut self) {
        for victim in self.capture_history.as_flattened_mut().as_flattened_mut() {
            *victim >>= 1;
        }
    }
        
    /// Gravity formula: adds `bonus` while smoothly clamping entries within [-350, 350]
    /// so quiet history never outranks Killer Moves (K0 = 500, K1 = 400).
    fn update_history_entry(entry: &mut i16, bonus: i32) {
        let clamped_bonus = bonus.clamp(-40, 40);
        let current = *entry as i32;
        *entry = (current + clamped_bonus - (current * clamped_bonus.abs()) / 350) as i16;
    }

    /// Call inside `negamax` when a quiet move (`forward_move.is_quiet()`) causes a beta cutoff (`alpha >= beta`).
    pub fn update_butterfly_history(
        &mut self,
        stm: usize,
        depth: i32,
        best_move: ForwardMove,
        failed_quiets: &[(ForwardMove, BoardPiece)],
    ) {
        let bonus = depth * depth;

        // Reward the quiet move that caused the cutoff
        Self::update_history_entry(
            &mut self.butterfly_history[stm][best_move.start_sq as usize][best_move.end_sq as usize],
            bonus,
        );

        // Apply malus to earlier quiet moves that failed to produce a cutoff
        for &(mv, _) in failed_quiets {
            Self::update_history_entry(
                &mut self.butterfly_history[stm][mv.start_sq as usize][mv.end_sq as usize],
                -bonus,
            );
        }
    }

    fn get_aspiration_delta(score: i16) -> i16 {
        let s = score as i32;
        // 12 cp base at 0 cp; adds ~1 cp at 150 cp, ~15 cp at 500 cp, caps at 60 cp
        let dynamic_pad = ((s * s) / 16_000).min(60) as i16;
        12 + dynamic_pad
    }

    // Search Entry Point
     pub fn root_search(
        &mut self,
        engine_age: i8,
        hard_budget_ms: u64,
    ) -> (ForwardMove, usize, usize) {
        let search_start = std::time::Instant::now();
        self.nodes_processed = 0;
        self.age = engine_age;
        self.previous_score = 0;

        self.age_butterfly_history();
        self.age_capture_history();

        let mut best_move_overall: ForwardMove = ForwardMove::NULL_MOVE;
        let mut depth: i8 = 1;

        loop {
            // Start aspiration windows at depth 5 (using the completed depth 4 baseline)
            let mut delta = if depth >= 5 && self.previous_score.abs() < MATE_THRESHOLD {
                Self::get_aspiration_delta(self.previous_score)
            } else {
                INFINITY
            };

            let mut alpha = if delta == INFINITY {
                -INFINITY
            } else {
                self.previous_score.saturating_sub(delta).max(-INFINITY)
            };

            let mut beta = if delta == INFINITY {
                INFINITY
            } else {
                self.previous_score.saturating_add(delta).min(INFINITY)
            };

            let exact_score;

            loop {
                let result = self.negamax(depth, 0, alpha, beta, best_move_overall, true);

                if result.was_aborted || self.stop_signal.load(Ordering::Relaxed) {
                    return (best_move_overall, self.nodes_processed, self.thread_id);
                }

                if result.score <= alpha {
                    // Fail-low: lower alpha from the fail-soft score and pull beta toward the midpoint
                    beta = ((alpha as i32 + beta as i32) / 2) as i16;
                    alpha = result.score.saturating_sub(delta).max(-INFINITY);
                    delta = delta.saturating_add(delta / 2 + 4);
                } else if result.score >= beta {
                    // Fail-high: save refutation move and raise beta from the fail-soft score
                    if result.best_move != ForwardMove::NULL_MOVE {
                        best_move_overall = result.best_move;
                    }
                    beta = result.score.saturating_add(delta).min(INFINITY);
                    delta = delta.saturating_add(delta / 2 + 4);
                } else {
                    // Exact score inside (alpha, beta): anchor next depth directly on the true score
                    exact_score = result.score;
                    self.previous_score = result.score;

                    if result.best_move != ForwardMove::NULL_MOVE {
                        best_move_overall = result.best_move;
                    }
                    break;
                }
            }

            let elapsed_ms = search_start.elapsed().as_millis() as u64;

            if self.thread_id == 0 {
                let nps = (self.nodes_processed as u64 * 1000) / elapsed_ms.max(1);
                println!(
                    "info depth {} score cp {} nodes {} nps {} time {} pv {:?}",
                    depth,
                    exact_score,
                    self.nodes_processed,
                    nps,
                    elapsed_ms,
                    best_move_overall
                );
            }

            if elapsed_ms >= hard_budget_ms
                || self.stop_signal.load(Ordering::Relaxed)
                || depth >= 100
            {
                break;
            }

            depth += 1;
        }

        (best_move_overall, self.nodes_processed, self.thread_id)
    }

    // Call this when entering a node (making a move)
    fn push_position(&mut self) {
        let hash = self.chess_board.zobrist_hash();
        self.traversed_positions[self.position_stack_len] = hash;
        self.position_stack_len += 1;
    }

    fn push_null_position(&mut self) {
        self.traversed_positions[self.position_stack_len] = 0;
        self.position_stack_len += 1;
    }
    
    fn pop_position(&mut self) {
        self.position_stack_len -= 1;
    }

    // Fast linear scan inside the L1 CPU cache stepping by 2
    fn is_three_move_repetition(&self, ply: i16) -> bool {
        let len = self.position_stack_len;
        if len < 5 {
            return false;
        }

        let current_hash = self.chess_board.zobrist_hash();
        let target_repeats = if ply > 0 { 2 } else { 3 };
        let mut count = 1;

        // Start 4 plies ago (`len - 5`), since 2 plies ago (`len - 3`) can never repeat
        let mut i = len - 5;

        loop {
            // Check BOTH `i` and `i + 1` so stepping by 2 never jumps over a `0` sentinel
            // (e.g., a null move or irreversible reset placed on an odd ply!)
            let h = self.traversed_positions[i];
            if h == 0 || self.traversed_positions[i + 1] == 0 {
                break;
            }

            if h == current_hash {
                count += 1;
                if count >= target_repeats {
                    return true;
                }
            }

            if i < 2 {
                break;
            }
            i -= 2;
        }

        false
    }

    pub fn process_move(&mut self, uci_move: String) {
        let move_command: ForwardMove = 
            parse_forward_move_with_board(uci_move, &self.chess_board);
        self.process_forward_move(move_command);
    }

    fn process_forward_move(&mut self, forward_move: ForwardMove) {
        let prev_castle_rights = self.chess_board.castle_rights();
        let prev_en_passant = self.chess_board.en_passant();
        let prev_zobrist_hash = self.chess_board.zobrist_hash();

        let parent_ply = self.history_index;
        let child_ply = parent_ply + 1;

        self.chess_board.increment_ply();

        let move_type = forward_move.move_type;

        // 1. Grab moved_piece BEFORE execute_move clears start_sq!
        let moved_piece = if move_type == MoveFlag::NULL {
            BoardPiece::NONE
        } else {
            self.chess_board.mailbox[forward_move.start_sq as usize]
        };

        // 2. Check king bucket crossing BEFORE execute_move (or adjust if your helper expects post-move state)
        let parent_needs_refresh = parent_ply > 0 && self.history[parent_ply - 1].needs_acc_refresh();
        let child_needs_refresh = if move_type == MoveFlag::NULL {
            self.push_null_position();
            parent_needs_refresh
        } else {
            self.push_position();
            parent_needs_refresh || self.chess_board.does_move_cross_king_bucket(forward_move)
        };

        // 3. Execute the move on the board
        let captured_piece = self.chess_board.execute_move(forward_move);

        // 4. Construct the packed 16-byte UndoMove with AccState
        let acc_state = if child_needs_refresh {
            AccState::NeedsRefresh
        } else {
            AccState::Dirty
        };

        self.history[parent_ply] = UndoMove::new(
            prev_zobrist_hash,
            forward_move.start_sq,
            forward_move.end_sq,
            forward_move.capture_sq,
            prev_castle_rights,
            prev_en_passant,
            move_type,
            captured_piece,
            moved_piece,
            acc_state,
        );

        self.history_index = child_ply;
    }

    fn process_backward_move(&mut self) {
        self.history_index -= 1;
        let undo_move = self.history[self.history_index];
        
        self.chess_board.decrement_ply();

        // ChessBoard Undo Move
        self.chess_board.unexecute_move(undo_move);
        self.pop_position();
    }

    // A simple, linear-logarithmic approximation using integer division:
    // R increases slowly as depth and move count grow.
    #[allow(clippy::too_many_arguments)]
        pub fn get_reduced_depth(
        &self,
        depth: i8,
        moves_tried: i8,
        is_pv: bool,
        is_killer: bool,
        is_countermove: bool,
        history_score: i16,
    ) -> i8 {
        let base_r = LMR_TABLE[depth.clamp(0, 63) as usize][moves_tried.clamp(0, 63) as usize] as i16;

        // Reduce less on PV nodes, killers, countermoves, and high-history moves
        let r = base_r
            - (is_pv as i16)
            - (is_killer as i16)
            - (is_countermove as i16)
            - (history_score / 5120);

        // Clamp to [1, depth - 1] so LMR never drops directly into quiescence search
        let max_depth = (depth as i16 - 1).max(1);
        (max_depth - r.max(0)).max(1) as i8
    }

    // Store Killer Move - No Captures (Entirely Branchless)
    pub fn store_killer_move(&mut self, new_killer_move: ForwardMove, ply: i16) {
        let ply_idx = (ply as usize) & 127;

        let k0 = self.killer_move_table[ply_idx][0];
        let k1 = self.killer_move_table[ply_idx][1];

        let match_k0 = k0 == new_killer_move;
        let match_k1 = k1 == new_killer_move;

        let next_slot0 = if match_k0 { k0 } else if match_k1 { k1 } else { new_killer_move };
        let next_slot1 = if match_k0 { k1 } else { k0 };

        // Save states back down into the table
        self.killer_move_table[ply_idx][0] = next_slot0;
        self.killer_move_table[ply_idx][1] = next_slot1;
    }

    // StockFish NMP Reduction algorithm
    fn calculate_nmp_reduction(&self, depth: i8, static_eval: i16, beta: i16) -> i8 {
        let base_reduction = 3 + (depth / 4);
        let eval_bonus = ((static_eval - beta) / 200).clamp(0, 3);

        base_reduction + (eval_bonus as i8)
    }

    // Static Eval
    fn static_eval(&mut self) -> i16 {
        self.chess_board.evaluate(
            &mut self.board_accumulator,
            &mut self.thread_buffer,
            &mut self.history,
        )
    }

    // Lazy Pick - Avoids expensive loops
    fn pick_next_move(moves: &mut ArrayVec<ForwardMove, 128>, current_idx: usize) {
        let slice = moves.as_mut_slice();
        let mut best_idx = current_idx;
        let mut best_score = slice[current_idx].pv_score;

        for (offset, m) in slice[current_idx + 1..].iter().enumerate() {
            if m.pv_score > best_score {
                best_score = m.pv_score;
                best_idx = current_idx + 1 + offset;
            }
        }

        if best_idx != current_idx {
            slice.swap(current_idx, best_idx);
        }
    }

    // Process Negamax
    // Transposition Table Summary
    // Exact -> Preivous Function call found a value between Alpha and Beta
    // - Pass Value to parent

    // LOWER BOUND (Fail-High / Beta Cutoff): 
    // - Previous search found a value that exceeded or met Beta.
    // - The true value is AT LEAST this high. 
    // - Action: alpha = cmp::max(alpha, retrieved_score)

    // UPPER BOUND (Fail-Low): 
    // - Previous search couldn't find any move that beat Alpha.
    // - The true value is AT MOST this low. 
    // - Action: beta = cmp::min(beta, retrieved_score)

    // True Value -> If we ran Min-Max all the way down with zero pruning
    // Alpha - Best value a Maximizer can guarantee, hence true value is greater than or equal to this
    // Beta - Worst value a Minimizer can guarantee, hence true value is else than or equal to this

    // Fail-Soft -> Allows the function to return a value completely outside the [alpha, beta] window
    // Hard CutOff -> Once a value causes alpha >= beta, stop the search

    // !self.stop_signal.load(Ordering::Relaxed) should be called prior to save as the search
    // is likely incompelte
    fn negamax(&mut self, depth: i8, ply: i16, mut alpha: i16, mut beta: i16, 
        pv_move_hint: ForwardMove, allow_null: bool) -> SearchResult {

        // 1. Halt Signal
        if self.nodes_processed & 0x3FFF == 0 && self.stop_signal.load(Ordering::Relaxed) {
            return SearchResult { 
                score: 0, 
                best_move: ForwardMove::NULL_MOVE, 
                was_aborted: true 
            };
        }

        self.nodes_processed += 1;
        
        // 2. Three Move Repetition Draw
        if self.is_three_move_repetition(ply) {
            return SearchResult {
                score: 0,
                best_move: ForwardMove::NULL_MOVE,
                was_aborted: false,
            };
        }

        let hash = self.chess_board.zobrist_hash();
        let king_in_check = self.chess_board.is_in_check(); 

        let original_alpha = alpha; 
        let original_beta = beta;
        let mut tt_hint = ForwardMove::NULL_MOVE;   

        // 3. Fail-Soft Transposition Table
        let tt_entry = self.transposition_table.probe(hash, ply);
        if tt_entry.flag != HashFlag::EMPTY {
            let retrieved_score = tt_entry.score;
            let retrieved_depth = tt_entry.depth;
            tt_hint = tt_entry.forward_move;

            if retrieved_depth >= depth {
                // EXACT: The true minimax value was found; return it immediately.
                if tt_entry.flag == HashFlag::EXACT {
                    return SearchResult {
                        score: retrieved_score,
                        best_move: tt_hint,
                        was_aborted: false,
                    };
                }
                    
                // LOWER BOUND: There is a retrieved score higher than beta
                // Stop search as the miminizer will not return retrieved_score
                else if tt_entry.flag == HashFlag::LOWERBOUND {
                    // Fail-Soft wants the true Value
                    if retrieved_score >= beta {
                        return SearchResult {
                            score: retrieved_score,
                            best_move: tt_hint,
                            was_aborted: false,
                        };
                    }
                    // True Value is at least this high, Maximizer is interested 
                    alpha = cmp::max(alpha, retrieved_score);
                }

                // UPPER BOUND: There was a previous searched that searched all values
                // and they are all below alpha 
                else if tt_entry.flag == HashFlag::UPPERBOUND {
                    // Fail-Soft wants the true Value
                    if retrieved_score <= alpha {
                        return SearchResult {
                            score: retrieved_score,
                            best_move: tt_hint,
                            was_aborted: false,
                        };
                    }
                    
                    // True Value is at most this high, Minimizer is interested
                    beta = cmp::min(beta, retrieved_score);
                }  
            }
        }

        // If No TT_Hint, revert to PV.
        let best_hint = if tt_hint != ForwardMove::NULL_MOVE {
            tt_hint
        } else {
            pv_move_hint
        };

        // Leaf Node Condition -> Drop into Quiescence Search
        // Q-Search uses Hard-Cut Off and the value is bounded between alpha - beta
        if depth <= 0 {
            return self.quiescence_search(alpha, beta, ply, 0);
        }

        let is_pv = (beta as i32) - (alpha as i32) > 1;
        let ply_idx = (ply as usize) & 127;

        let static_eval = if king_in_check {
            0
        } else {
            self.static_eval()
        };

        let abs_eval = static_eval.saturating_abs();

        // Estimate static NNUE MAE: 30 cp @ <=150 cp -> ~83 cp @ <=1000 cp
        let estimated_mae = if abs_eval <= 150 {
            30
        } else {
            30 + ((abs_eval - 150) / 16).min(53)
        };

        // 4. Reverse Futility Pruning (Tighter 55 cp/ply inside high-confidence band, capped at depth 5)
        if !is_pv
            && !king_in_check
            && depth <= 5
            && beta.abs() < MATE_THRESHOLD
        {
            let per_ply_margin = 55 + ((estimated_mae - 30) * 3 / 4);
            let tail_pad = if abs_eval > 150 { estimated_mae - 30 } else { 0 };

            let rfp_margin = (per_ply_margin * depth as i16) + tail_pad;

            if static_eval - rfp_margin >= beta {
                let fail_soft_score = static_eval - rfp_margin;

                self.transposition_table.store(
                    hash,
                    fail_soft_score,
                    depth,
                    ply,
                    self.age,
                    best_hint,
                    HashFlag::LOWERBOUND,
                );

                return SearchResult {
                    score: fail_soft_score,
                    best_move: ForwardMove::NULL_MOVE,
                    was_aborted: false,
                };
            }
        }

        // 5. Pure Fail-Soft Null Move Pruning (With high-eval NNUE uncertainty buffer
        if !is_pv
            && allow_null
            && !king_in_check
            && depth >= 3
            && ply > 0
            && self.chess_board.has_non_pawn_material_for_active_side()
            && beta.abs() < MATE_THRESHOLD
        {
            let nmp_margin = if abs_eval <= 150 {
                0
            } else {
                (estimated_mae - 30) * 2 / 3 // 0 cp @ <=150 cp, scaling up to +35 cp @ 1000 cp
            };

            if static_eval >= beta + nmp_margin {
                let reduction = self.calculate_nmp_reduction(depth, static_eval, beta);
                let next_depth = depth.saturating_sub(reduction).max(0);

                let null_move = ForwardMove::NULL_MOVE;
                self.move_stack[ply_idx] = (BoardPiece::NONE, 0);
                self.process_forward_move(null_move);

                let null_result = self.negamax(
                    next_depth,
                    ply + 1,
                    -beta,
                    -beta + 1,
                    ForwardMove::NULL_MOVE,
                    false,
                );
                let null_score = -null_result.score;

                self.process_backward_move();

                if null_result.was_aborted {
                    return SearchResult {
                        score: 0,
                        best_move: ForwardMove::NULL_MOVE,
                        was_aborted: true,
                    };
                }

                if null_score >= beta {
                    let verified_score = if null_score >= MATE_THRESHOLD {
                        beta
                    } else {
                        null_score
                    };

                    self.transposition_table.store(
                        hash,
                        verified_score,
                        depth,
                        ply,
                        self.age,
                        best_hint,
                        HashFlag::LOWERBOUND,
                    );

                    return SearchResult {
                        score: verified_score,
                        best_move: ForwardMove::NULL_MOVE,
                        was_aborted: false,
                    };
                }
            }
        }

        let mut legal_moves_played = 0;
        let mut best_move = ForwardMove::NULL_MOVE;
        let mut best_score = -MATE_VALUE;

        let cont_1ply = if ply_idx >= 1 {
            let (p1_mover, p1_to) = self.move_stack[ply_idx - 1];
            &self.cont_history_1ply[p1_mover as usize][p1_to]
        } else {
            &EMPTY_CONT_HISTORY
        };

        let cont_2ply = if ply_idx >= 2 {
            let (p2_mover, p2_to) = self.move_stack[ply_idx - 2];
            &self.cont_history_2ply[p2_mover as usize][p2_to]
        } else {
            &EMPTY_CONT_HISTORY
        };

        let mut gen_moves = ArrayVec::<ForwardMove, 128>::new();
        self.chess_board.generate_moves(
            &mut gen_moves,
            pv_move_hint,
            tt_hint,
            ply,
            &self.killer_move_table,
            &self.butterfly_history,
            &self.capture_history,
            cont_1ply,
            cont_2ply,
            false,
        );

        // 6. Move Search Loop
        let is_high_confidence = abs_eval <= 150;
        let can_prune_safely = !is_pv && !king_in_check && (alpha.abs() < MATE_THRESHOLD - 256);

        // Futility Pruning (depth <= 2): skip quiet moves that cannot bridge the score deficit to alpha
        let can_fp = can_prune_safely && (depth <= 2);
        let fp_uncertainty_pad = if is_high_confidence { 0 } else { estimated_mae - 30 };
        let futility_margin = 70 + (depth as i16) * 65 + fp_uncertainty_pad;
        let can_static_fp = can_fp && (static_eval + futility_margin <= alpha);

        // Late Move Pruning (LMP): cap quiet moves searched at low depths
        let can_lmp = can_prune_safely && (depth <= 3);
        let depth_sq = (depth as i16) * (depth as i16);
        let tighten_lmp = (is_high_confidence && (static_eval + 70 < alpha)) as i16;
        let lmp_limit = (3 + depth_sq) - tighten_lmp * (1 + (depth_sq + 1) / 2);

        // SEE margins
        let can_see_prune = can_prune_safely && (depth <= 8);
        let quiet_see_margin = -50 * (depth as i16);
        let capture_see_margin = -20 * depth_sq;

        // History Leaf Pruning (depth <= 3): prune quiet moves with terrible combined history
        let can_hist_prune = can_prune_safely && (depth <= 3);
        let hist_prune_threshold = -2000 * (depth as i32);

        let stm = self.chess_board.active_player() as usize;

        // LMR Pruning
        let p1_ctx = if ply_idx >= 1 && self.move_stack[ply_idx - 1].0 != BoardPiece::NONE {
            let (p1_mover, p1_to) = self.move_stack[ply_idx - 1];
            Some((p1_mover as usize, p1_to))
        } else {
            None
        };

        let p2_ctx = if ply_idx >= 2 && self.move_stack[ply_idx - 2].0 != BoardPiece::NONE {
            let (p2_mover, p2_to) = self.move_stack[ply_idx - 2];
            Some((p2_mover as usize, p2_to))
        } else {
            None
        };

        // Track searched legal moves so they receive history malus if a later move fails high
        let mut failed_quiets = [(ForwardMove::NULL_MOVE, BoardPiece::NONE); 64];
        let mut failed_quiet_count = 0;
        let mut failed_captures = [(0usize, 0usize, 0usize); 32];
        let mut failed_capture_count = 0;

        for i in 0..gen_moves.len() {
            Self::pick_next_move(&mut gen_moves, i);
            let forward_move = gen_moves[i];

            let is_capture = matches!(forward_move.move_type, MoveFlag::CAPTURE | MoveFlag::ENPASSANT);
            let is_promotion = matches!(
                forward_move.move_type,
                MoveFlag::PROMOTIONQUEEN
                    | MoveFlag::PROMOTIONROOK
                    | MoveFlag::PROMOTIONBISHOP
                    | MoveFlag::PROMOTIONKNIGHT
            );
            let is_quiet = forward_move.is_quiet();
            let is_killer = forward_move == self.killer_move_table[ply_idx][0]
                || forward_move == self.killer_move_table[ply_idx][1];

            let lmr_move_threshold = 1 + (is_pv as i16);

            // Fetch mover early so we can compute combined quiet history for pruning & LMR
            let mover = self.chess_board.mailbox_piece(forward_move.start_sq);
            let combined_quiet_hist = if is_quiet {
                let b_hist = self.butterfly_history[stm][forward_move.start_sq as usize]
                    [forward_move.end_sq as usize] as i32;
                let c1_hist = p1_ctx.map_or(0, |(p1_m, p1_t)| {
                    self.cont_history_1ply[p1_m][p1_t][mover as usize][forward_move.end_sq as usize] as i32
                });
                let c2_hist = p2_ctx.map_or(0, |(p2_m, p2_t)| {
                    self.cont_history_2ply[p2_m][p2_t][mover as usize][forward_move.end_sq as usize] as i32
                });
                b_hist + c1_hist + c2_hist
            } else {
                0
            };

            // 1. Pre-Move Pruning Gates: only call `gives_check` if the move is eligible to be pruned
            let will_pre_prune = legal_moves_played > 0
                && is_quiet
                && !is_killer
                && (can_static_fp
                    || (can_lmp && (legal_moves_played as i16) > lmp_limit)
                    || (can_hist_prune && combined_quiet_hist < hist_prune_threshold));

            // 2. Main-Search SEE Pruning (shallow depths, non-PV, not in check, past move 0)
            if !will_pre_prune
                && can_see_prune
                && legal_moves_played > 0
                && !is_killer
                && !is_promotion
            {
                let see_margin = if is_quiet {
                    quiet_see_margin
                } else {
                    capture_see_margin
                };

                if !self.chess_board.see_ge(forward_move, see_margin) {
                    continue;
                }
            }

            // 3. Lazy `gives_check` for Frontier Extension & LMR (must include losing captures if LMR reduces them)
            let is_losing_capture = !will_pre_prune
                && is_capture
                && !is_promotion
                && depth >= 2
                && (legal_moves_played as i16) >= lmr_move_threshold
                && !king_in_check
                && !self.chess_board.see_ge(forward_move, 0);

            let mover = self.chess_board.mailbox_piece(forward_move.start_sq);
            let cap_tuple = if is_capture {
                let victim = self.chess_board.mailbox_piece(forward_move.capture_sq);
                (
                    mover as usize,
                    forward_move.end_sq as usize,
                    victim as usize,
                )
            } else {
                (0, 0, 0)
            };

            // Record move at current ply BEFORE recursing so child plies can index Continuation History
            self.move_stack[ply_idx] = (mover, forward_move.end_sq as usize);

            self.process_forward_move(forward_move);
            self.transposition_table.prefetch(self.chess_board.zobrist_hash());

            // Pseudo-legal move exposes own king to check: undo and skip
            if self.chess_board.is_previous_player_king_in_check() {
                self.process_backward_move();
                continue;
            }

            let move_gives_check = self.chess_board.is_in_check();

            // Apply Futility / Late Move Pruning if the quiet move did not give check
            if will_pre_prune && !move_gives_check {
                self.process_backward_move();
                continue;
            }

            legal_moves_played += 1;

            // 3. Frontier Extension: extend checking moves or promotions right at the PV horizon
            let extend_frontier = (depth == 1)
                && (ply < 12)
                && is_pv
                && (move_gives_check || is_promotion);
            let next_depth = (depth - 1) + (extend_frontier as i8);

            // 4. Principal Variation Search (PVS) & Late Move Reductions (LMR)
            let mut score;
            if legal_moves_played == 1 {
                let search_result = self.negamax(
                    next_depth,
                    ply + 1,
                    -beta,
                    -alpha,
                    ForwardMove::NULL_MOVE,
                    is_pv,
                );
                if search_result.was_aborted {
                    self.process_backward_move();
                    return SearchResult {
                        score: 0,
                        best_move: ForwardMove::NULL_MOVE,
                        was_aborted: true,
                    };
                }
                score = -search_result.score;
            } else {
                let lmr_eligibility = !extend_frontier
                    && depth >= 2
                    && (legal_moves_played as i16) > lmr_move_threshold
                    && !king_in_check
                    && (is_quiet || is_losing_capture)
                    && !move_gives_check;

                let mut search_depth = next_depth;
                if lmr_eligibility {
                    let is_countermove = false;
                    let history_score = self.butterfly_history[stm][forward_move.start_sq as usize]
                        [forward_move.end_sq as usize];

                    search_depth = self.get_reduced_depth(
                        depth,
                        legal_moves_played,
                        is_pv,
                        is_killer,
                        is_countermove,
                        history_score,
                    );

                    // Extra 1-ply reduction when static_eval is far below alpha inside high-confidence band
                    if is_high_confidence && !is_pv && (static_eval + 90 < alpha) && legal_moves_played > 4 {
                        search_depth = (search_depth - 1).max(1);
                    }
                }

                // Null-window probe (`allow_null = true` for child node)
                let probe_result = self.negamax(
                    search_depth,
                    ply + 1,
                    -alpha - 1,
                    -alpha,
                    ForwardMove::NULL_MOVE,
                    true,
                );

                if probe_result.was_aborted {
                    self.process_backward_move();
                    return SearchResult {
                        score: 0,
                        best_move: ForwardMove::NULL_MOVE,
                        was_aborted: true,
                    };
                }
                score = -probe_result.score;

                // Full-depth null-window re-search if LMR reduced probe beat alpha
                if score > alpha && search_depth < next_depth {
                    let research_result = self.negamax(
                        next_depth,
                        ply + 1,
                        -alpha - 1,
                        -alpha,
                        ForwardMove::NULL_MOVE,
                        true,
                    );
                    if research_result.was_aborted {
                        self.process_backward_move();
                        return SearchResult {
                            score: 0,
                            best_move: ForwardMove::NULL_MOVE,
                            was_aborted: true,
                        };
                    }
                    score = -research_result.score;
                }

                // Full-window PV re-search if null-window probe failed high inside (alpha, beta)
                if score > alpha && score < beta {
                    let pv_result = self.negamax(
                        next_depth,
                        ply + 1,
                        -beta,
                        -alpha,
                        ForwardMove::NULL_MOVE,
                        true,
                    );
                    if pv_result.was_aborted {
                        self.process_backward_move();
                        return SearchResult {
                            score: 0,
                            best_move: ForwardMove::NULL_MOVE,
                            was_aborted: true,
                        };
                    }
                    score = -pv_result.score;
                }
            }

            self.process_backward_move();

            // 5. Alpha-Beta Score & Cutoff Tracking
            if score > best_score {
                best_score = score;
                best_move = forward_move;

                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        if is_quiet {
                            // Update killer table on quiet beta-cutoffs
                            if forward_move != self.killer_move_table[ply_idx][0] {
                                self.killer_move_table[ply_idx][1] = self.killer_move_table[ply_idx][0];
                                self.killer_move_table[ply_idx][0] = forward_move;
                            }

                            let failed_quiet_slice = &failed_quiets[..failed_quiet_count];

                            // Reward cutoff quiet move & apply malus to earlier failed quiet moves
                            self.update_butterfly_history(
                                stm,
                                depth as i32,
                                forward_move,
                                failed_quiet_slice,
                            );

                            // Update 1-ply (Countermove) and 2-ply (Follow-up) Continuation History
                            self.update_continuation_history(
                                ply_idx,
                                depth as i32,
                                mover,
                                forward_move,
                                failed_quiet_slice,
                            );

                            // Penalize any captures searched before this quiet cutoff that failed to refute
                            if failed_capture_count > 0 {
                                self.update_capture_history(
                                    depth as i32,
                                    (0, 0, 0),
                                    &failed_captures[..failed_capture_count],
                                );
                            }
                        } else if is_capture {
                            self.update_capture_history(
                                depth as i32,
                                cap_tuple,
                                &failed_captures[..failed_capture_count],
                            );
                        }

                        break;
                    }
                }
            }

            // Track failed moves for history malus on subsequent beta-cutoffs
            if is_quiet && failed_quiet_count < failed_quiets.len() {
                failed_quiets[failed_quiet_count] = (forward_move, mover);
                failed_quiet_count += 1;
            } else if is_capture && failed_capture_count < failed_captures.len() {
                failed_captures[failed_capture_count] = cap_tuple;
                failed_capture_count += 1;
            }
        }

        // 4. Handle terminal nodes cleanly if no legal moves exist
        if legal_moves_played == 0 {
            let terminal_score = if king_in_check {
                -MATE_VALUE + ply
            } else {
                0
            };

            self.transposition_table.store(
                hash, terminal_score,
                depth, ply, self.age,
                ForwardMove::NULL_MOVE, HashFlag::EXACT
            );

            return SearchResult { 
                score: terminal_score, 
                best_move: ForwardMove::NULL_MOVE,
                was_aborted: false
            };
        }

        // Pure Fail-Soft TT Storage and Return Contract
        let final_hash_flag = if best_score <= original_alpha {
            HashFlag::UPPERBOUND // Fail-Low: Checked everything, all moves sucked
        } else if best_score >= original_beta {
            HashFlag::LOWERBOUND // Fail-High: Pruned early, found a refutation
        } else {
            HashFlag::EXACT
        };
        
        self.transposition_table.store(
            hash, best_score, 
            depth, ply, self.age,
            best_move, final_hash_flag
        );

        SearchResult { 
            score: best_score, 
            best_move, 
            was_aborted: false 
        }
    }

    // Quiescence Search -> Q-Search only uses Score and was_aborted. 
    // Fail-Soft -> Allows the function to return a value completely outside the [alpha, beta] window
    // Hard Cut-Off -> Once a value causes alpha >= beta, stop the search
    pub fn quiescence_search(
        &mut self,
        mut alpha: i16,
        beta: i16,
        ply: i16,
        q_ply: i16,
    ) -> SearchResult {    
        // 1. Halt Signal
        if self.nodes_processed & 0x3FFF == 0 && self.stop_signal.load(Ordering::Relaxed) {
            return SearchResult { 
                score: 0, 
                best_move: ForwardMove::NULL_MOVE,
                was_aborted: true,
            };
        }

        // Nodes Processed
        self.nodes_processed += 1;

        let is_first_qply = q_ply == 0;
        let king_in_check = self.chess_board.is_in_check();

        // 2. Three Move Repetition Draw
        if (is_first_qply || king_in_check) && self.is_three_move_repetition(ply) {
            return SearchResult { 
                score: 0, 
                best_move: ForwardMove::NULL_MOVE,
                was_aborted: false,
            };
        }

        // 3. Hard Depth/Ply Cap: prevents check-evasion explosions and stack overflows
        if q_ply >= MAX_Q_PLY {
            let stand_pat = self.static_eval();
            return SearchResult {
                score: stand_pat,
                best_move: ForwardMove::NULL_MOVE,
                was_aborted: false,
            };
        }

        let hash = self.chess_board.zobrist_hash();
        let original_alpha = alpha;
        let original_beta = beta;
        let mut tt_hint = ForwardMove::NULL_MOVE;

        // 4. Transposition Table Probe
        let tt_entry = self.transposition_table.probe(hash, ply);
        if tt_entry.flag != HashFlag::EMPTY {
            tt_hint = tt_entry.forward_move;
        }

        // 5. Standing Pat & Quiet Check Eligibility
        let mut best_score;
        let mut best_move = ForwardMove::NULL_MOVE;
        let mut static_eval = 0;
        let mut search_quiet_checks = false;

        if !king_in_check {
            static_eval = self.static_eval();
            best_score = static_eval;

            // Determine if quiet checks will be searched BEFORE validating TT depth
            search_quiet_checks = is_first_qply && (static_eval.saturating_add(120) >= alpha);
        } else {
            best_score = -MATE_VALUE + ply;
        }

        // q_depth strictly reflects whether checks are searched (-1) or only captures/promotions (-2)
        let q_depth: i8 = if king_in_check || search_quiet_checks { -1 } else { -2 };

        // 4. Tranposition Table
        let tt_entry = self.transposition_table.probe(hash, ply);
        if tt_entry.flag != HashFlag::EMPTY && tt_entry.depth >= q_depth {
            let retrieved_score = tt_entry.score;

            // EXACT: The true minimax value was found; return it immediately.
            if tt_entry.flag == HashFlag::EXACT {
                return SearchResult { 
                    score: retrieved_score, 
                    best_move: tt_hint,
                    was_aborted: false,
                };
            }
            // LOWER BOUND: The true score is AT LEAST this high. 
            else if tt_entry.flag == HashFlag::LOWERBOUND {
                if retrieved_score >= beta {
                    return SearchResult {
                        score: retrieved_score,
                        best_move: tt_hint,
                        was_aborted: false,
                    };
                }
                alpha = cmp::max(alpha, retrieved_score);
            }
            // UPPER BOUND: The true score is AT MOST this high.
            else if tt_entry.flag == HashFlag::UPPERBOUND &&
                retrieved_score <= alpha {

                return SearchResult {
                    score: retrieved_score,
                    best_move: tt_hint,
                    was_aborted: false,
                };
            } 
        }

        // Stand-Pat Beta Cutoff & Alpha Raise (executed after TT check)
        if !king_in_check {
            if best_score >= beta {
                self.transposition_table.store(
                    hash,
                    best_score,
                    q_depth,
                    ply,
                    self.age,
                    tt_hint,
                    HashFlag::LOWERBOUND,
                );

                return SearchResult {
                    score: best_score,
                    best_move: ForwardMove::NULL_MOVE,
                    was_aborted: false,
                };
            }

            if best_score > alpha {
                alpha = best_score;
            }
        }

        // 6. Generate tactical moves (or all evasions if in check) onto the stack
        let mut gen_moves = ArrayVec::<ForwardMove, 128>::new();
        let mut legal_moves_played = 0;

        let only_tactical = !king_in_check && !search_quiet_checks;
        self.chess_board.generate_moves(
            &mut gen_moves,
            ForwardMove::NULL_MOVE,
            tt_hint,
            ply,
            &self.killer_move_table,
            &self.butterfly_history,
            &self.capture_history,
            &EMPTY_CONT_HISTORY,
            &EMPTY_CONT_HISTORY,
            only_tactical,
        );

        // 7. Quiescence Search Loop (Delta Pruning + SEE Placeholder)
        const DELTA_MARGIN: i16 = 200;
        let has_non_pawn = self.chess_board.has_non_pawn_material_for_active_side();

        for i in 0..gen_moves.len() {
            Self::pick_next_move(&mut gen_moves, i);
            let forward_move = gen_moves[i];

            let is_quiet = forward_move.is_quiet();
            if !king_in_check && forward_move.is_capture() {
                // Static_eval + DELTA_MARGIN < alpha and if capture value cannot make up gap cut.
                let see_threshold = if has_non_pawn {
                    0.max(alpha.saturating_sub(static_eval).saturating_sub(DELTA_MARGIN))
                } else {
                    0
                };

                if !self.chess_board.see_ge(forward_move, see_threshold) {
                    continue;
                }
            }
                
            // --- STATE COMMITMENT & LEGALITY FILTER ---
            self.process_forward_move(forward_move);
            self.transposition_table.prefetch(self.chess_board.zobrist_hash());

            if self.chess_board.is_previous_player_king_in_check() {
                self.process_backward_move();
                continue;
            }

            // On q_ply == 0 when searching quiet checks, skip quiet moves that didn't deliver check
            if search_quiet_checks && is_quiet && !self.chess_board.is_in_check() {
                self.process_backward_move();
                continue;
            }

            legal_moves_played += 1;

            // --- RECURSIVE SEARCH CASCADE ---
            let search_result = self.quiescence_search(-beta, -alpha, ply + 1, q_ply + 1);
            self.process_backward_move();

            if search_result.was_aborted {
                return SearchResult {
                    score: 0,
                    best_move: ForwardMove::NULL_MOVE,
                    was_aborted: true,
                };
            }

            let score = -search_result.score;
            if score > best_score {
                best_score = score;
                best_move = forward_move;

                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
        }

        // 8. Checkmate/Stalemate Terminal Node Resolutions
        if legal_moves_played == 0 && king_in_check {
            let terminal_score = -MATE_VALUE + ply;

            self.transposition_table.store(
                hash,
                terminal_score,
                q_depth,
                ply,
                self.age,
                ForwardMove::NULL_MOVE,
                HashFlag::EXACT,
            );

            return SearchResult {
                score: terminal_score,
                best_move: ForwardMove::NULL_MOVE,
                was_aborted: false,
            };
        }

        // 9. Pure Fail-Soft TT Storage and Return Contract
        let final_hash_flag = if best_score <= original_alpha {
            HashFlag::UPPERBOUND
        } else if best_score >= original_beta {
            HashFlag::LOWERBOUND
        } else {
            HashFlag::EXACT
        };

        self.transposition_table.store(
            hash,
            best_score,
            q_depth,
            ply,
            self.age,
            best_move,
            final_hash_flag,
        );

        SearchResult {
            score: best_score,
            best_move,
            was_aborted: false,
        }
    }
}