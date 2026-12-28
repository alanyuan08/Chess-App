use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::thread;
use rust_compute::chess_game::{ChessGame, init_attack_tables};

const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Debug, Clone, Copy, Default)]
pub struct SearchLimits {
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: u64,
    pub binc: u64,
    pub movestogo: Option<u64>,
    pub movetime: Option<u64>,
    pub depth: Option<u32>,
    pub nodes: Option<u64>,
    pub infinite: bool,
}

fn parse_go_limits(tokens: &[&str]) -> SearchLimits {
    let mut limits = SearchLimits::default();
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "wtime" if i + 1 < tokens.len() => {
                limits.wtime = tokens[i + 1].parse().ok();
                i += 1;
            }
            "btime" if i + 1 < tokens.len() => {
                limits.btime = tokens[i + 1].parse().ok();
                i += 1;
            }
            "winc" if i + 1 < tokens.len() => {
                limits.winc = tokens[i + 1].parse().unwrap_or(0);
                i += 1;
            }
            "binc" if i + 1 < tokens.len() => {
                limits.binc = tokens[i + 1].parse().unwrap_or(0);
                i += 1;
            }
            "movestogo" if i + 1 < tokens.len() => {
                limits.movestogo = tokens[i + 1].parse().ok();
                i += 1;
            }
            "movetime" if i + 1 < tokens.len() => {
                limits.movetime = tokens[i + 1].parse().ok();
                i += 1;
            }
            "depth" if i + 1 < tokens.len() => {
                limits.depth = tokens[i + 1].parse().ok();
                i += 1;
            }
            "nodes" if i + 1 < tokens.len() => {
                limits.nodes = tokens[i + 1].parse().ok();
                i += 1;
            }
            "infinite" => {
                limits.infinite = true;
            }
            _ => {}
        }
        i += 1;
    }
    limits
}

/// Computes the hard millisecond budget; `root_search` enforces a 55% soft limit
/// (extending to 85% if the root best move changes).
fn allocate_hard_time_ms(
    limits: SearchLimits,
    is_white_turn: bool,
    overhead_ms: u64,
    is_first_move: bool,
) -> u64 {
    if let Some(mt) = limits.movetime {
        return mt.saturating_sub(overhead_ms).max(5);
    }
    if limits.infinite || limits.depth.is_some() || limits.nodes.is_some() {
        return u64::MAX / 2;
    }

    let (time_left, inc) = if is_white_turn {
        (limits.wtime, limits.winc)
    } else {
        (limits.btime, limits.binc)
    };

    match time_left {
        Some(t) => {
            let moves_to_go = limits.movestogo.unwrap_or(20).max(1);
            let mut hard = t / moves_to_go + inc;

            // Boost the first move of the game by 1.8x to warm up the TT and history tables
            if is_first_move {
                hard = (hard * 18) / 10;
            }

            let max_safe = ((t * 50) / 100).saturating_sub(overhead_ms);
            hard.saturating_sub(overhead_ms).min(max_safe).max(15)
        }
        None => 1000,
    }
}

fn handle_position(game: &ChessGame, args: &[&str]) -> bool {
    if args.is_empty() {
        return true;
    }

    let mut moves_idx = None;
    let mut base_white = true;

    if args[0] == "startpos" {
        game.reset_board_rust(STARTPOS_FEN);
        if args.len() > 1 && args[1] == "moves" {
            moves_idx = Some(2);
        }
    } else if args[0] == "fen" {
        let moves_pos = args.iter().position(|&t| t == "moves");
        let fen_end = moves_pos.unwrap_or(args.len());
        let fen = args[1..fen_end].join(" ");
        base_white = fen.split_whitespace().nth(1).unwrap_or("w") == "w";
        game.reset_board_rust(&fen);
        if let Some(idx) = moves_pos {
            moves_idx = Some(idx + 1);
        }
    }

    let mut move_count = 0;
    if let Some(idx) = moves_idx {
        for &m in &args[idx..] {
            game.update_workers_rust(m.to_string());
            move_count += 1;
        }
    }

    if move_count % 2 == 0 {
        base_white
    } else {
        !base_white
    }
}

fn main() {
    init_attack_tables();

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    let mut threads: usize = 1;
    let mut hash_mb: usize = 64;
    let mut move_overhead_ms: u64 = 30;
    let mut game: Option<Arc<ChessGame>> = None;
    let mut search_handle: Option<thread::JoinHandle<()>> = None;
    let mut is_white_turn = true;
    let mut is_first_search_of_game = true;

    for line in stdin.lock().lines() {
        let cmd = match line {
            Ok(l) => l.trim().to_string(),
            Err(_) => break,
        };
        if cmd.is_empty() {
            continue;
        }

        let tokens: Vec<&str> = cmd.split_whitespace().collect();
        match tokens[0] {
            "uci" => {
                writeln!(stdout, "id name AlanBot").unwrap();
                writeln!(stdout, "id author AlanYuan").unwrap();
                writeln!(stdout, "option name Hash type spin default 64 min 16 max 4096").unwrap();
                writeln!(stdout, "option name Threads type spin default 1 min 1 max 64").unwrap();
                writeln!(stdout, "option name Move Overhead type spin default 30 min 0 max 5000").unwrap();
                writeln!(stdout, "uciok").unwrap();
            }
            "setoption" => {
                if let (Some(n_idx), Some(v_idx)) = (
                    tokens.iter().position(|&t| t == "name"),
                    tokens.iter().position(|&t| t == "value"),
                ) {
                    let name = tokens[n_idx + 1..v_idx].join(" ").to_lowercase();
                    let val = tokens[v_idx + 1..].join(" ");
                    match name.as_str() {
                        "threads" => {
                            let new_threads = val.parse().unwrap_or(1).clamp(1, 64);
                            if new_threads != threads {
                                stop_and_join(&game, &mut search_handle);
                                threads = new_threads;
                                game = None;
                            }
                        }
                        "hash" => {
                            let new_hash = val.parse().unwrap_or(64).clamp(16, 4096);
                            if new_hash != hash_mb {
                                stop_and_join(&game, &mut search_handle);
                                hash_mb = new_hash;
                                game = None;
                            }
                        }
                        "move overhead" => {
                            move_overhead_ms = val.parse().unwrap_or(30).clamp(0, 5000);
                        }
                        _ => {}
                    }
                }
            }
            "isready" => {
                game.get_or_insert_with(|| {
                    Arc::new(ChessGame::init_with_hash(threads, hash_mb, 10))
                });
                writeln!(stdout, "readyok").unwrap();
            }
            "ucinewgame" => {
                stop_and_join(&game, &mut search_handle);
                if let Some(ref g) = game {
                    g.new_game_rust();
                }
                is_white_turn = true;
                is_first_search_of_game = true;
            }
            "position" => {
                stop_and_join(&game, &mut search_handle);
                let g = game.get_or_insert_with(|| {
                    Arc::new(ChessGame::init_with_hash(threads, hash_mb, 10))
                });
                is_white_turn = handle_position(g, &tokens[1..]);
            }
            "go" => {
                stop_and_join(&game, &mut search_handle);
                let g = game.get_or_insert_with(|| {
                    Arc::new(ChessGame::init_with_hash(threads, hash_mb, 10))
                });

                let limits = parse_go_limits(&tokens[1..]);
                let g_clone = Arc::clone(g);
                let overhead = move_overhead_ms;
                let warm_up = is_first_search_of_game;
                is_first_search_of_game = false;

                search_handle = Some(thread::spawn(move || {
                    let hard_budget_ms =
                        allocate_hard_time_ms(limits, is_white_turn, overhead, warm_up);
                    let best_move = g_clone.compute_next_move_rust(hard_budget_ms);

                    let mut out = io::stdout().lock();
                    let _ = writeln!(out, "bestmove {}", best_move);
                    let _ = out.flush();
                }));
            }
            "stop" => {
                stop_and_join(&game, &mut search_handle);
            }
            "quit" => {
                stop_and_join(&game, &mut search_handle);
                break;
            }
            _ => {}
        }
        stdout.flush().unwrap();
    }
}

fn stop_and_join(game: &Option<Arc<ChessGame>>, search_handle: &mut Option<thread::JoinHandle<()>>) {
    if let Some(ref g) = game {
        g.stop_search();
    }
    if let Some(h) = search_handle.take() {
        let _ = h.join();
    }
}