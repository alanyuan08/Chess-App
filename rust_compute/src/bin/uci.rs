use rust_compute::chess_game::ChessGame;
use std::io::{self, BufRead, Write};

const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

fn main() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    let mut threads: usize = 1;
    let mut hash_mb: usize = 64;
    let mut game: Option<ChessGame> = None;
    let mut is_white_turn = true;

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
                writeln!(stdout, "option name Hash type spin default 64 min 16 max 1024").unwrap();
                writeln!(stdout, "option name Threads type spin default 1 min 1 max 16").unwrap();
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
                        "threads" => threads = val.parse().unwrap_or(1).max(1),
                        "hash" => hash_mb = val.parse().unwrap_or(64).clamp(16, 1024),
                        _ => {}
                    }
                    game = None;
                }
            }
            "isready" => {
                if game.is_none() {
                    let equiv_secs = (hash_mb / (16 * threads)).max(1) as u64;
                    game = Some(ChessGame::init(threads, equiv_secs));
                }
                writeln!(stdout, "readyok").unwrap();
            }
            "ucinewgame" => {
                if let Some(ref g) = game {
                    g.new_game_rust();
                }
            }
            "position" => {
                let g = game.get_or_insert_with(|| ChessGame::init(threads, 2));
                is_white_turn = handle_position(g, &tokens[1..]);
            }
            "go" => {
                let g = game.get_or_insert_with(|| ChessGame::init(threads, 2));
                let budget_ms = parse_go_time_ms(&tokens[1..], is_white_turn);
                let best_move = g.compute_next_move_rust(budget_ms);
                writeln!(stdout, "bestmove {}", best_move).unwrap();
            }
            "stop" => {
                if let Some(ref g) = game {
                    g.stop_search();
                }
            }
            "quit" => break,
            _ => {}
        }
        stdout.flush().unwrap();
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

    if move_count % 2 == 0 { base_white } else { !base_white }
}

fn parse_go_time_ms(args: &[&str], is_white: bool) -> u64 {
    let mut wtime: Option<u64> = None;
    let mut btime: Option<u64> = None;
    let mut winc: u64 = 0;
    let mut binc: u64 = 0;
    let mut movetime: Option<u64> = None;
    let mut movestogo: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "wtime" => { wtime = args.get(i + 1).and_then(|v| v.parse().ok()); i += 1; }
            "btime" => { btime = args.get(i + 1).and_then(|v| v.parse().ok()); i += 1; }
            "winc" => { winc = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(0); i += 1; }
            "binc" => { binc = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(0); i += 1; }
            "movetime" => { movetime = args.get(i + 1).and_then(|v| v.parse().ok()); i += 1; }
            "movestogo" => { movestogo = args.get(i + 1).and_then(|v| v.parse().ok()); i += 1; }
            _ => {}
        }
        i += 1;
    }

    if let Some(mt) = movetime {
        return mt.saturating_sub(15).max(10);
    }

    let (rem, inc) = if is_white {
        (wtime.unwrap_or(10_000), winc)
    } else {
        (btime.unwrap_or(10_000), binc)
    };

    let safe_rem = rem.saturating_sub(25);
    let divisor = movestogo.unwrap_or(25).max(1);
    let budget = (safe_rem / divisor) + (inc / 2);

    budget.min(safe_rem / 3).max(10)
}
