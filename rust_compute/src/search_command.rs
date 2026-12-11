use crate::move_command::*;

pub enum SearchCommand {
    NewGame,
    ResetBoard { 
        fen: String 
    },
    UpdateHistory { 
        uci_move: String 
    },
    StartSearch { 
        age: i8, 
        hard_budget_ms: u64 
    },
}

pub struct WorkerSearchResult {
    pub nodes_processed: usize,
    pub thread_best_move: ForwardMove,
    pub thread_id: usize,
    pub age: i8,
}

#[derive(Clone, Copy)]
pub struct SearchResult {
    pub score: i16,
    pub best_move: ForwardMove,
    pub was_aborted: bool,
}
