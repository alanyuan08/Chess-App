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
pub static EMPTY_KILLERS: [[ForwardMove; 2]; 64] = [[ForwardMove::NULL_MOVE; 2]; 64];
pub static EMPTY_HISTORY: [[[i16; 64]; 64]; 2] = [[[0; 64]; 64]; 2];
pub static EMPTY_CAPTURE_HISTORY: [[[i16; 13]; 64]; 13] = [[[0; 13]; 64]; 13];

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
    
    stop_signal: Arc<AtomicBool>,
    age: i8,
}

impl SearchWorker {
    pub fn new(
        transposition_table: Arc<TranspositionTable>,
        nnue_network: &'static NnueNetwork,
        l1_classifer: &'static L1Classifier,
        stop_signal: Arc<AtomicBool>,
        thread_id: usize,
    ) -> Self {

        let mut board_accumulator = AccumulatorHistory::default();
        let mut chess_board = ChessBoard::new(nnue_network, l1_classifer);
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

    #[inline]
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
    #[inline(always)]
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

    /// Main NNUE dataset filter (`cut == False`):
    /// Uses pure-material `tactical_qsearch` (100/300/300/500/900, zero SEE pruning)
    /// to detect whether the side to move has a forced >= 50 cp material gain.
    pub fn compute_volatility_target(&mut self, fen: &str) -> f32 {
        // 1. Reset per-position traversal & node counters cleanly
        self.position_stack_len = 0;
        self.history_index = 0;
        self.age = self.age.wrapping_add(1);

        // 2. Load FEN & refresh self.board_accumulator
        let _ = self.chess_board.set_fen(fen, &mut self.board_accumulator);

        // 3. Pure material baseline (100/300/300/500/900)
        let static_a: i16 = self.chess_board.material_eval();

        // 4. Zero-window pure-material tactical Q-search [static_a + 49, static_a + 50]
        let alpha = static_a.saturating_add(49);
        let beta = static_a.saturating_add(50);

        let q_score = self.tactical_qsearch(alpha, beta, 0);

        // 5. Binary target: 1.0 if material swings >= 50 cp, else 0.0
        if q_score >= beta {
            1.0
        } else {
            0.0
        }
    }

    // Quiet Gate dataset target (`cut == True`):
    /// Uses full NNUE `quiescence_search` to detect if the side to move has a >= 50 cp swing
    /// relative to `static_eval()`. Returns `1.0` if volatile, else `0.0`.
    pub fn compute_volatility_target_qsearch(&mut self, fen: &str) -> f32 {
        // 1. Reset per-position traversal & node counters cleanly
        self.position_stack_len = 0;
        self.history_index = 0;
        self.age = self.age.wrapping_add(1);

        // 2. Load FEN & refresh self.board_accumulator
        let _ = self.chess_board.set_fen(fen, &mut self.board_accumulator);

        // 3. Full NNUE static baseline
        let static_a: i16 = self.static_eval();

        // 4. Zero-window NNUE Q-search [static_a + 49, static_a + 50]
        let alpha = static_a.saturating_add(49);
        let beta = static_a.saturating_add(50);

        let q_score = self.quiescence_search(alpha, beta, 0, 0);

        // 5. Binary target: 1.0 if NNUE q-search swings >= 50 cp, else 0.0
        if q_score.score >= beta {
            1.0
        } else {
            0.0
        }
    }

    #[inline(always)]
    fn add_history_gravity(entry: &mut i16, bonus: i32) {
        let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
        *entry += (clamped - (*entry as i32 * clamped.abs()) / MAX_HISTORY) as i16;
    }

    #[inline]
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

    #[inline]
    pub fn age_butterfly_history(&mut self) {
        for entry in self.butterfly_history.as_flattened_mut().as_flattened_mut() {
            *entry >>= 1;
        }
    }

    #[inline]
    fn age_capture_history(&mut self) {
        for victim in self.capture_history.as_flattened_mut().as_flattened_mut() {
            *victim >>= 1;
        }
    }
        
    /// Gravity formula: adds `bonus` while smoothly clamping entries within [-350, 350]
    /// so quiet history never outranks Killer Moves (K0 = 500, K1 = 400).
    #[inline(always)]
    fn update_history_entry(entry: &mut i16, bonus: i32) {
        let clamped_bonus = bonus.clamp(-40, 40);
        let current = *entry as i32;
        *entry = (current + clamped_bonus - (current * clamped_bonus.abs()) / 350) as i16;
    }

    /// Call inside `negamax` when a quiet move (`forward_move.is_quiet()`) causes a beta cutoff (`alpha >= beta`).
    #[inline]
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

    #[inline(always)]
    fn get_aspiration_delta(score: i16, root_volatility_logit: i32) -> i16 {
        let abs_score = score.saturating_abs();

        // < -1024 = verified quiet state (zero tactical captures -> tighten by -25 cp)
        // > +1024 = verified hanging pieces / tactical tension (widen by +25 cp)
        let volatility_adj = -((root_volatility_logit < -1024) as i16) * 25
            + ((root_volatility_logit > 1024) as i16) * 25;

        35 + ((abs_score > 100) as i16) * 10
           + ((abs_score > 250) as i16) * 20
           + ((abs_score > 450) as i16) * 30
           + volatility_adj
    }
    
    // Search Entry Point
    pub fn root_search(&mut self, engine_age: i8, hard_budget_ms: u64) -> (ForwardMove, usize, usize) {
        let search_start = std::time::Instant::now();
        self.nodes_processed = 0;
        self.age = engine_age;

        self.age_butterfly_history();
        self.age_capture_history();

        let root_volatility_logit = if self.chess_board.is_in_check() {
            0
        } else {
            let _ = self.static_eval();
            self.capture_volatility()
        };

        let mut best_move_overall: ForwardMove = ForwardMove::NULL_MOVE;
        let mut prev_best_move: ForwardMove = ForwardMove::NULL_MOVE;
        let mut depth = 1;

        let mut alpha = -INFINITY;
        let mut beta = INFINITY;

        while depth <= MAX_DEPTH {
            let mut delta = if alpha > -INFINITY && beta < INFINITY {
                (beta - alpha) / 2
            } else {
                15
            };

            let mut result = self.negamax(depth, 0, alpha, beta, best_move_overall, true);

            if !result.was_aborted && !self.stop_signal.load(Ordering::Acquire) {
                while result.score <= alpha || result.score >= beta {
                    if result.score <= alpha {
                        beta = alpha.saturating_add(beta) / 2;
                        alpha = if delta >= 200 {
                            -INFINITY
                        } else {
                            result.score.saturating_sub(delta)
                        };
                    } else if result.score >= beta {
                        // Do NOT overwrite best_move_overall until the widened re-search finishes cleanly
                        beta = if delta >= 200 {
                            INFINITY
                        } else {
                            result.score.saturating_add(delta)
                        };
                    }

                    delta = delta.saturating_mul(2);
                    result = self.negamax(depth, 0, alpha, beta, best_move_overall, true);

                    if result.was_aborted || self.stop_signal.load(Ordering::Acquire) {
                        break;
                    }
                }
            }

            // Only commit the new best move and emit UCI `info` when the entire depth finishes cleanly
            if !self.stop_signal.load(Ordering::Acquire) && !result.was_aborted {
                if result.best_move != ForwardMove::NULL_MOVE {
                    best_move_overall = result.best_move;
                }

                if self.thread_id == 0 {
                    let elapsed_ms = search_start.elapsed().as_millis() as u64;
                    let nps = if elapsed_ms > 0 {
                        (self.nodes_processed as u128 * 1000 / elapsed_ms as u128) as u64
                    } else {
                        0
                    };

                    println!(
                        "info depth {} score cp {} nodes {} nps {} time {} pv {}",
                        depth,
                        result.score,
                        self.nodes_processed,
                        nps,
                        elapsed_ms,
                        parse_uci(best_move_overall)
                    );

                    if depth >= MAX_DEPTH {
                        self.stop_signal.store(true, Ordering::SeqCst);
                        break;
                    }

                    let soft_pct = if depth > 1 && best_move_overall != prev_best_move {
                        85
                    } else {
                        55
                    };
                    let soft_limit_ms = (hard_budget_ms * soft_pct) / 100;

                    if elapsed_ms >= soft_limit_ms {
                        self.stop_signal.store(true, Ordering::SeqCst);
                        break;
                    }
                }

                prev_best_move = best_move_overall;

                if depth >= 4 && result.score.abs() < MATE_THRESHOLD - 100 {
                    let next_delta = Self::get_aspiration_delta(result.score, root_volatility_logit);
                    alpha = result.score.saturating_sub(next_delta);
                    beta = result.score.saturating_add(next_delta);
                } else {
                    alpha = -INFINITY;
                    beta = INFINITY;
                }
            } else {
                break;
            }

            depth += 1;
        }

        (best_move_overall, self.nodes_processed, self.thread_id)
    }

    // Call this when entering a node (making a move)
    #[inline(always)]
    fn push_position(&mut self) {
        let hash = self.chess_board.zobrist_hash();
        self.traversed_positions[self.position_stack_len] = hash;
        self.position_stack_len += 1;
    }

    #[inline(always)]
    fn push_null_position(&mut self) {
        self.traversed_positions[self.position_stack_len] = 0;
        self.position_stack_len += 1;
    }
    
    #[inline(always)]
    fn pop_position(&mut self) {
        self.position_stack_len -= 1;
    }

    // Fast linear scan inside the L1 CPU cache stepping by 2
    #[inline(always)]
    fn is_three_move_repetition(&self, ply: i16) -> bool {
        let len = self.position_stack_len;
        if len < 5 {
            return false;
        }

        let current_hash = self.chess_board.zobrist_hash();
        let target_repeats = if ply > 0 { 2 } else { 3 };
        let mut count = 1;
        let mut i = len - 3;

        while self.traversed_positions[i] != 0 {
            if self.traversed_positions[i] == current_hash {
                count += 1;
                if count == target_repeats {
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
        // Store Value prior to Executing Move
        let prev_castle_rights = self.chess_board.castle_rights(); 
        let prev_en_passant = self.chess_board.en_passant();
        self.chess_board.increment_ply();

        let mut captured_piece = BoardPiece::NONE;
        let move_type = forward_move.move_type;

        if forward_move.move_type == MoveFlag::NULL {
            self.chess_board.execute_move(forward_move); 
            self.chess_board.null_move_accumulator(&mut self.board_accumulator);

            self.push_null_position(); 
        } else {
            if self.chess_board.does_move_cross_king_bucket(forward_move) {
                captured_piece = self.chess_board.execute_move(forward_move);
                self.chess_board.create_accumulator_from_scratch(&mut self.board_accumulator);
            } else {
                let prev_castle_rights = self.chess_board.castle_rights();
                captured_piece = self.chess_board.make_move_with_accumulator(
                    forward_move,
                    prev_castle_rights,
                    &mut self.board_accumulator,
                );
            }
            self.push_position();
        }

        self.history[self.history_index] = UndoMove {
            start_sq: forward_move.start_sq,
            end_sq: forward_move.end_sq,
            capture_sq: forward_move.capture_sq,
            prev_castle_rights,
            prev_en_passant,
            move_type,
            captured_piece,
        };
        self.history_index += 1;
    }

    fn process_backward_move(&mut self) {
        if self.history_index == 0 {
            return;
        }

        self.history_index -= 1;
        let undo_move = self.history[self.history_index];
        self.chess_board.unmake_move();

        // ChessBoard Undo Move
        self.chess_board.unexecute_move(undo_move);
        self.pop_position();
    }

    // A simple, linear-logarithmic approximation using integer division:
    // R increases slowly as depth and move count grow.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn get_reduced_depth(
        &self,
        depth: i8,
        moves_tried: i8,
        is_pv: bool,
        is_killer: bool,
        is_countermove: bool,
        history_score: i16,
        is_high_volatility: bool,
        is_extra_quiet_prune: bool,
    ) -> i8 {
        // 1. Safe array bounds clamping
        let d = depth.clamp(0, 63) as usize;
        let m = moves_tried.clamp(0, 63) as usize;
        let base_reduction = LMR_TABLE[d][m] as i16;

        // 2. Protect PV nodes, killers, and countermoves (-1 ply each)
        let pv_bonus = is_pv as i16;
        let killer_bonus = is_killer as i16;
        let counter_bonus = is_countermove as i16;

        // 3. History-modulated LMR: proven quiet moves get reduced less; failing moves get reduced more
        let hist_adj = (history_score as i32 / 5120) as i16;

        // 4. L1Classifier capture-volatility & high-confidence adjustments
        let volatility_relief = is_high_volatility as i16;
        let confidence_penalty = is_extra_quiet_prune as i16;

        let reduction = (base_reduction
            - pv_bonus
            - killer_bonus
            - counter_bonus
            - hist_adj
            - volatility_relief
            + confidence_penalty)
            .max(0);

        // 5. Branchless clamp to [1, depth - 1] so LMR never drops straight to depth 0 Q-search
        let max_reduced = ((depth as i16) - 1).max(1);
        ((depth as i16) - 1 - reduction).clamp(1, max_reduced) as i8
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
    #[inline]
    fn calculate_nmp_reduction(&self, depth: i8, static_eval: i16, beta: i16) -> i8 {
        let base_reduction = 3 + (depth / 4);
        let eval_bonus = ((static_eval - beta) / 200).clamp(0, 3);

        base_reduction + (eval_bonus as i8)
    }

    // Static Eval
    #[inline]
    fn static_eval(&mut self) -> i16 {
        self.chess_board.evaluate(&self.board_accumulator, &mut self.thread_buffer)
    }

    // L1-Resident Tactical Capture Volatility Gate (reuses `thread_buffer.l1_output` filled by `static_eval()`)
    #[inline]
    fn capture_volatility(&self) -> i32 {
        self.chess_board.forward_logit(&self.thread_buffer)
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

        let (static_eval, volatility_logit) = if king_in_check {
            (0, 0)
        } else {
            (self.static_eval(), self.capture_volatility())
        };

        let is_pv = beta - alpha > 1;
        let is_super_quiet = volatility_logit < -1024;
        let is_high_volatility = volatility_logit > 1024;

        // 4. Reverse Futility Pruning (Non-PV nodes, capture-settled & fortress-aware margin)
        let is_high_confidence = (static_eval.abs() <= 150) && is_super_quiet;
        let hc = is_high_confidence as i16;
        let extreme_score_pad = ((static_eval.abs() > 250) as i16) * 45;
        let max_rfp_depth = 3 + (hc as i8);

        let ply_idx = (ply as usize) & 127;

        if !is_pv
            && depth <= max_rfp_depth
            && !king_in_check
            && beta.abs() < MATE_THRESHOLD
        {
            // Add a small tactical pad when capture volatility is elevated (> +0.50 logit = +512)
            let capture_volatility_pad = (is_high_volatility as i16) * 30;
            let rfp_margin = ((70 - hc * 20) * depth as i16)
                + (45 - hc * 5)
                + extreme_score_pad
                + capture_volatility_pad;
            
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

        // 5. Pure Fail-Soft Null Move Pruning (Non-PV nodes only)
        if !is_pv
            && allow_null
            && !king_in_check
            && depth >= 3
            && ply > 0
            && self.chess_board.has_non_pawn_material_for_active_side()
            && beta.abs() < MATE_THRESHOLD
            && static_eval >= beta
        {
            // Calculate reduction (ensure reduction accounts for the null-move ply)
            let reduction = self.calculate_nmp_reduction(depth, static_eval, beta);
            let next_depth = depth.saturating_sub(reduction).max(0);

            // Execute null move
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
                // Never return or store unverified mate scores from a null-move search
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

        let mut gen_moves = ArrayVec::<ForwardMove, 256>::new();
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
            is_super_quiet,
            is_high_volatility,
        );

         // 6. Move Search Loop
        let is_high_confidence = (static_eval.abs() <= 150) && is_super_quiet;
        let can_prune_safely = !is_pv & !king_in_check & (alpha.abs() < MATE_THRESHOLD - 256);

        // Futility Pruning (depth <= 2): skip quiet moves that cannot bridge the score deficit to alpha
        let can_fp = can_prune_safely & (depth <= 2);
        let futility_margin = 90 + (depth as i16) * 80 - (is_super_quiet as i16) * 20;
        let can_static_fp = can_fp && (static_eval + futility_margin <= alpha);

        // Late Move Pruning (LMP):
        let can_lmp = can_prune_safely & (depth <= 3);
        let depth_sq = depth * depth;
        let tighten_lmp = (is_high_confidence & (static_eval + 70 < alpha)) as i8;
        let lmp_limit = (3 + depth_sq) - tighten_lmp * (1 + (depth_sq + 1) / 2);

        let stm = self.chess_board.player_index(self.chess_board.active_player());

        // Track searched legal quiet moves so they receive malus if a later quiet move fails high
        let mut failed_quiets = [(ForwardMove::NULL_MOVE, BoardPiece::NONE); 64];
        let mut failed_quiet_count = 0;
        let mut failed_captures = [(0usize, 0usize, 0usize); 32];
        let mut failed_capture_count = 0;

        for forward_move in &gen_moves {
            let is_capture = matches!(forward_move.move_type, MoveFlag::CAPTURE | MoveFlag::ENPASSANT);
            let is_promotion = matches!(
                forward_move.move_type,
                MoveFlag::PROMOTIONQUEEN
                    | MoveFlag::PROMOTIONROOK
                    | MoveFlag::PROMOTIONBISHOP
                    | MoveFlag::PROMOTIONKNIGHT
            );
            let is_quiet = forward_move.is_quiet();
            let is_killer = *forward_move == self.killer_move_table[ply_idx][0]
                || *forward_move == self.killer_move_table[ply_idx][1];

            let lmr_move_threshold = 1 + (is_pv as i8);

            // Lazy `gives_check`: aligned strictly with Frontier Extension (ply < 12),
            // pre-pruning protection, and LMR eligibility (depth >= 2, move > threshold)
            let will_pre_prune = legal_moves_played > 0
                && is_quiet
                && !is_killer
                && (can_static_fp || (can_lmp && legal_moves_played > lmp_limit));
            let need_check = (depth == 1 && ply < 12)
                || will_pre_prune
                || (depth >= 2 && legal_moves_played > lmr_move_threshold && !king_in_check && is_quiet);

            let gives_check = if need_check {
                self.chess_board.gives_check(*forward_move)
            } else {
                false
            };

            // 2. Pre-Move Pruning Gates (skip `make_move` / `unmake_move` completely)
            if will_pre_prune && !gives_check {
                continue;
            }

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

            // Record the move at the current ply BEFORE recursing so child plies can index
            // 1-ply (Countermove) and 2-ply (Follow-up) Continuation History
            self.move_stack[ply_idx] = (mover, forward_move.end_sq as usize);

            self.process_forward_move(*forward_move);

            // Pseudo-legal move exposes own king to check: undo and skip
            if self.chess_board.is_previous_player_king_in_check() {
                self.process_backward_move();
                continue;
            }

            legal_moves_played += 1;

            // 3. Frontier Extension (HalfKAv2_hm without threat inputs):
            let extend_frontier = (depth == 1)
                && (ply < 12)
                && (is_pv || !is_super_quiet)
                && (gives_check || is_promotion);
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
                    return SearchResult { score: 0, best_move: ForwardMove::NULL_MOVE, was_aborted: true };
                }
                score = -search_result.score;
            } else {
                // Allow LMR on quiet moves AND losing captures (SEE < 0) starting at depth >= 2
                let is_losing_capture = is_capture
                    && !is_promotion
                    && self.chess_board.see_move(*forward_move) < 0;

                let lmr_eligibility = !extend_frontier
                    && depth >= 2
                    && legal_moves_played > lmr_move_threshold
                    && !king_in_check
                    && (is_quiet || is_losing_capture)
                    && !gives_check;

                let mut search_depth = next_depth;
                if lmr_eligibility {
                    let is_countermove = false;
                    let history_score = self.butterfly_history[stm][forward_move.start_sq as usize]
                        [forward_move.end_sq as usize];
                    let is_extra_quiet_prune = is_high_confidence
                        && !is_pv
                        && (static_eval + 90 < alpha)
                        && (legal_moves_played > 4);

                    search_depth = self.get_reduced_depth(
                        depth,
                        legal_moves_played,
                        is_pv,
                        is_killer,
                        is_countermove,
                        history_score,
                        is_high_volatility,
                        is_extra_quiet_prune,
                    );
                }

                // Null-window probe (`is_pv = false` because alpha..alpha+1 is a zero window)
                let probe_result = self.negamax(
                    search_depth,
                    ply + 1,
                    -alpha - 1,
                    -alpha,
                    ForwardMove::NULL_MOVE,
                    false,
                );

                if probe_result.was_aborted {
                    self.process_backward_move();
                    return SearchResult { score: 0, best_move: ForwardMove::NULL_MOVE, was_aborted: true };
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
                        false,
                    );
                    if research_result.was_aborted {
                        self.process_backward_move();
                        return SearchResult { score: 0, best_move: ForwardMove::NULL_MOVE, was_aborted: true };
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
                        return SearchResult { score: 0, best_move: ForwardMove::NULL_MOVE, was_aborted: true };
                    }
                    score = -pv_result.score;
                }
            }

            self.process_backward_move();

            // 5. Alpha-Beta Score & Cutoff Tracking
            if score > best_score {
                best_score = score;
                best_move = *forward_move;

                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        if is_quiet {
                            // Update killer table on quiet beta-cutoffs
                            if *forward_move != self.killer_move_table[ply_idx][0] {
                                self.killer_move_table[ply_idx][1] = self.killer_move_table[ply_idx][0];
                                self.killer_move_table[ply_idx][0] = *forward_move;
                            }

                            let failed_quiet_slice = &failed_quiets[..failed_quiet_count];

                            // Reward cutoff quiet move & apply malus to earlier failed quiet moves
                            self.update_butterfly_history(
                                stm,
                                depth as i32,
                                *forward_move,
                                failed_quiet_slice,
                            );

                            // Update 1-ply (Countermove) and 2-ply (Follow-up) Continuation History
                            self.update_continuation_history(
                                ply_idx,
                                depth as i32,
                                mover,
                                *forward_move,
                                failed_quiet_slice,
                            );
                        }

                        if is_capture {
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
                failed_quiets[failed_quiet_count] = (*forward_move, mover);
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

        // 2. Three Move Repetition Draw
        if self.is_three_move_repetition(ply) {
            return SearchResult { 
                score: 0, 
                best_move: ForwardMove::NULL_MOVE,
                was_aborted: false,
            };
        }

        // 2. Hard Depth/Ply Cap: prevents check-evasion explosions and stack overflows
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

        // Determine Q_Depth
        let is_first_qply = q_ply == 0;
        let king_in_check = self.chess_board.is_in_check();
        let q_depth: i8 = -2 + ((king_in_check | is_first_qply) as i8);

        // 3. Tranposition Table
        let tt_entry = self.transposition_table.probe(hash, ply);
        if tt_entry.flag != HashFlag::EMPTY {
            let retrieved_score = tt_entry.score;
            tt_hint = tt_entry.forward_move;

            // EXACT: The true minimax value was found; return it immediately.
            if tt_entry.depth >= q_depth {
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
        }

        // 4. Standing Pat (static_eval is skipped completely when king_in_check is true)
        let mut best_score;
        let mut best_move = ForwardMove::NULL_MOVE;
        let mut search_quiet_checks = false;

        if !king_in_check {
            let static_eval = self.static_eval();
            best_score = static_eval;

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

            // Only generate & test non-capturing checks on q_ply == 0 when within 120 cp of alpha
            search_quiet_checks = is_first_qply && (static_eval + 120 >= alpha);
        } else {
            best_score = -MATE_VALUE + ply;
        }

        // Generate tactical moves (or all evasions if in check) onto the stack
        let mut gen_moves = ArrayVec::<ForwardMove, 256>::new();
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
            false,
            false,
        );

        // 5. Quiescence Search (SEE + Delta Pruning)
        for forward_move in &gen_moves {
            if search_quiet_checks && forward_move.is_quiet() && !self.chess_board.gives_check(*forward_move) {
                continue;
            }

            // --- STATE COMMITMENT & LEGALITY FILTER ---
            self.process_forward_move(*forward_move);
            if self.chess_board.is_previous_player_king_in_check() {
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
                best_move = *forward_move;

                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
        }

        // 6. Checkmate/Stalemate Terminal Node Resolutions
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

        // Pure Fail-Soft TT Storage and Return Contract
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

    // Pure capture/promotion tactical Q-search mirroring `quiescence_search` check-probe logic:
    /// - When not in check: stands pat at `material_eval()`, and on `q_ply == 0` when
    ///   `static_eval + 120 >= alpha`, also generates and searches quiet checking moves.
    /// - When in check: initializes `best_score = -MATE_VALUE + (q_ply as i16)` and searches ALL legal evasions.
    pub fn tactical_qsearch(
        &mut self,
        mut alpha: i16,
        beta: i16,
        q_ply: i16,
    ) -> i16 {
        const MAX_TACTICAL_Q_PLY: i16 = 6;

        if q_ply >= MAX_TACTICAL_Q_PLY {
            return self.chess_board.material_eval();
        }

         // 2. Three Move Repetition Draw (only check after at least 1 ply has been played)
        if q_ply > 0 && self.is_three_move_repetition(q_ply) {
            return 0;
        }

        let is_first_qply = q_ply == 0;
        let king_in_check = self.chess_board.is_in_check();
        let mut best_score;
        let mut search_quiet_checks = false;

        // 1. Standing Pat (static material eval is skipped when king_in_check is true)
        if !king_in_check {
            let static_eval = self.chess_board.material_eval();
            best_score = static_eval;

            if best_score >= beta {
                return best_score;
            }
            if best_score > alpha {
                alpha = best_score;
            }

            // Only generate & test non-capturing checks on q_ply == 0 when within 120 cp of alpha
            search_quiet_checks = is_first_qply && (static_eval + 120 >= alpha);
        } else {
            best_score = -MATE_VALUE + (q_ply as i16);
        }

        // Generate tactical moves (or all evasions if in check, or all moves to filter quiet checks at q_ply == 0)
        let mut gen_moves = ArrayVec::<ForwardMove, 256>::new();
        let only_tactical = !king_in_check && !search_quiet_checks;

        self.chess_board.generate_moves(
            &mut gen_moves,
            ForwardMove::NULL_MOVE,
            ForwardMove::NULL_MOVE,
            (q_ply as i16).min(63),
            &EMPTY_KILLERS,
            &EMPTY_HISTORY,
            &EMPTY_CAPTURE_HISTORY,
            &EMPTY_CONT_HISTORY,
            &EMPTY_CONT_HISTORY,
            only_tactical,
            false,
            false,
        );

        let mut legal_moves_played = 0u16;

        for forward_move in &gen_moves {
            // At q_ply == 0 with search_quiet_checks active, skip non-checking quiet moves
            if search_quiet_checks && forward_move.is_quiet() && !self.chess_board.gives_check(*forward_move) {
                continue;
            }

            self.process_forward_move(*forward_move);
            if self.chess_board.is_previous_player_king_in_check() {
                self.process_backward_move();
                continue;
            }
            legal_moves_played += 1;

            let score = -self.tactical_qsearch(-beta, -alpha, q_ply + 1);
            self.process_backward_move();

            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
        }

        // Checkmate detection when in check with zero legal evasions
        if king_in_check && legal_moves_played == 0 {
            return -MATE_VALUE + (q_ply as i16);
        }

        best_score
    }
}