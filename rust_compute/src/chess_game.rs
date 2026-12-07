use std::sync::atomic::{ AtomicBool, AtomicUsize, Ordering };
use crossbeam_channel::{ unbounded, Sender, Receiver };
use pyo3::prelude::*;
use pyo3::types::PyString;
use pyo3::exceptions::PyRuntimeError;
use std::sync::Arc;
use std::thread;
use std::time::{ Instant, Duration };

use crate::bishop_mask::*;
use crate::rook_mask::*;
use crate::lmr_table::*;
use crate::transposition_table::*;
use crate::search_worker::*;
use crate::parser::*;
use crate::nnue_network::*;
use crate::search_command::*;
use crate::move_command::*;

pub const MAX_DEPTH: i8 = 35;

// When a thread finishes, if it exceeds the time, it will send the 
// termination signal to the other threads.

// The other threads the single every 2048 executions
pub const MAX_Q_PLY: i16 = 12;

pub const INFINITY: i16 = 32000;
pub const MATE_VALUE: i16 = 30000;

pub const MATE_THRESHOLD: i16 = MATE_VALUE - ((MAX_DEPTH * 2) as i16);

// Capture History Max
pub const MAX_HISTORY: i32 = 16_384;

// Max Game Moves
pub const MAX_GAME_MOVES: usize = 256;

// Model path
pub const MODEL_PATH: &str = "nnue-training/nnue_weights.bin";
pub const CLASSIFIER_MODEL_PATH: &str = "nnue-training/nnue_q_search_weights.bin";

pub fn recommended_cache_mb(threads: usize, time_limit_secs: u64) -> usize {
    const MIN_CACHE_MB: usize = 16;
    const MAX_CACHE_MB: usize = 1024;

    // ~16 MB per thread per second of search time
    let raw_mb = threads * time_limit_secs as usize * 16;

    // Clamp between 16 MB and 1024 MB
    let clamped = raw_mb.clamp(MIN_CACHE_MB, MAX_CACHE_MB);

    // Snap to the next power of 2 (since MAX_CACHE_MB is 1024, this will never exceed 1024)
    clamped.next_power_of_two()
}

#[pyclass]
pub struct ChessGame {
    _transposition_table: Arc<TranspositionTable>,
    _nnue_network: &'static NnueNetwork,
    _l1_classifier: &'static L1Classifier,

    worker_channels: Vec<Sender<SearchCommand>>, 
    search_result_channel: Receiver<WorkerSearchResult>,

    stop_signal: Arc<AtomicBool>, 
    search_age: Arc<AtomicUsize>, 

    thread_count: usize,
    search_time_limit: u64,
}

#[pymethods]
impl ChessGame {
    #[new]
    #[pyo3(signature = (thread_count = 1, search_time_limit = 10))]
    fn new(thread_count: usize, search_time_limit: u64) -> Self {
        let thread_count = thread_count.max(1);
        let search_time_limit = search_time_limit.max(1);
        let cache_mb = recommended_cache_mb(thread_count, search_time_limit);

        // 1. Safely stream the 25MB packed matrix from disk straight onto the heap
        let network_box = NnueNetwork::load_from_file(MODEL_PATH)
            .expect("Catastrophic Initializer Failure: Could not load NNUE model file matrices");

        // Leak the Box memory to acquire an immutable reference for all search threads
        let _nnue_network: &'static NnueNetwork = Box::leak(network_box);    

        // 2.  Stream the 8.08KB L1 volatility classifier onto the heap and leak for 'static thread sharing
        let classifier_box = L1Classifier::load_from_file(CLASSIFIER_MODEL_PATH)
            .expect("Catastrophic Initializer Failure: Could not load L1Classifier model file");

        // Leak the Box memory to acquire an immutable reference for all search threads
        let _l1_classifier: &'static L1Classifier = Box::leak(classifier_box);

        // 3. Transposition Tables
        let _transposition_table = Arc::new(TranspositionTable::new(cache_mb));

        // 4. Create a Fleet of Workers to maintain in between
        let mut worker_channels = Vec::with_capacity(thread_count);
        let stop_signal = Arc::new(AtomicBool::new(false));

        // 5. Search Age
        let search_age = Arc::new(AtomicUsize::new(0));

        // 6. Main Thread Receiver
        let (main_sender, main_reciever) = unbounded::<WorkerSearchResult>(); 

        // 7. Create Worker Threads
        for thread_id in 0..thread_count {
            // Create Worker Sender / Reciever
            let (worker_sender, worker_reciever) = unbounded::<SearchCommand>();
            worker_channels.push(worker_sender);

            // Clone Sender for Main Thread
            let main_sender_clone = main_sender.clone(); 

            // Clone Transposition table Arc
            let tt_arc = Arc::clone(&_transposition_table);

            // Clone Stop Signal
            let stop_signal_clone = Arc::clone(&stop_signal);

            thread::spawn(move || {
                let mut search_worker = SearchWorker::new(
                    tt_arc, _nnue_network, _l1_classifier, stop_signal_clone, thread_id);

                // Worker Thread Execution
                while let Ok(command) = worker_reciever.recv() {
                    match command {
                        SearchCommand::UpdateHistory { uci_move } => {
                            // Incrementally update the worker's internal state/NNUE accumulators
                            search_worker.process_move(uci_move);
                        }
                        SearchCommand::StartSearch { age } => {
                            let (thread_best_move, nodes_processed, thread_id) = 
                                search_worker.root_search(age);

                            let _ = main_sender_clone.send(
                                WorkerSearchResult { nodes_processed, thread_best_move, thread_id }
                            );
                        }
                    }
                }
            });
        }
        Self {
            _transposition_table,
            _nnue_network,
            _l1_classifier,

            worker_channels,
            search_result_channel: main_reciever,
            stop_signal,
            search_age,

            thread_count,
            search_time_limit
        }
    }
    
    // Update Workers
    pub fn update_workers<'py>(
        &self,
        py: Python<'py>, 
        uci_move: String
    ) -> PyResult<Bound<'py, PyString>> { 
        for result_tx in &self.worker_channels {
            let _ = result_tx.send(SearchCommand::UpdateHistory { 
                uci_move: uci_move.clone() 
            });
        }

        Ok(PyString::new(py, ""))
    }

    // Prev Moves provided in UCI Format
    pub fn compute_next_move<'py>(
        &self,
        py: Python<'py>, 
    ) -> PyResult<Bound<'py, PyString>> {  
        
        // 1. Reset the Start
        let mut total_nodes_processed = 0;
        let start_time = Instant::now();

        let engine_age_reference = self.search_age.fetch_add(1, Ordering::Relaxed) + 1;
        self.stop_signal.store(false, Ordering::Relaxed);

        // 2. Initiate Search
        for result_tx in &self.worker_channels {
            let _ = result_tx.send(SearchCommand::StartSearch { age: engine_age_reference as i8 });
        }

        // 3. Initiate SEARCH_TIME_LIMIT second safety timer worker 
        let stop_signal_clone = Arc::clone(&self.stop_signal); 
        let search_age_clone = Arc::clone(&self.search_age); 
        let search_limit = self.search_time_limit;
        
        thread::spawn(move || {
            thread::sleep(Duration::from_secs(search_limit));

            let live_engine_age = search_age_clone.load(Ordering::Relaxed);

            if live_engine_age == engine_age_reference {       
                stop_signal_clone.store(true, Ordering::Relaxed);
            }
        });

        // 4. Wait for all Threads to exit
        let mut best_move = String::new();
        for _ in 0..self.thread_count {
            match self.search_result_channel.recv() {
                Ok(result) => {
                    total_nodes_processed += result.nodes_processed;
                    
                    if result.thread_id == 0 {
                        let unwrap_move: ForwardMove = result.thread_best_move;
                        best_move = parse_uci(unwrap_move);
                    }
                }
                Err(_) => {
                    return Err(PyRuntimeError::new_err("Search worker thread crashed unexpectedly"));
                }
            }
        }

        // 5. Return to Python
        let elapsed_time = start_time.elapsed();
        println!("{} Nodes Procesed in {} milliseconds", 
            total_nodes_processed, elapsed_time.as_millis());
                
        let py_str = PyString::new(py, &best_move);
        let py_obj = py_str.into_pyobject(py)?.unbind();
        Ok(py_obj.into_bound(py))
    }
}

#[pyfunction]
pub fn init_attack_tables() {
    let _ = *BISHOP_ATTACKS;
    let _ = *ROOK_ATTACKS;
    let _ = *LMR_TABLE;
}
