use std::sync::{
    atomic::AtomicBool,
    Arc,
};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{
    chess_game::*,
    search_worker::SearchWorker,
    transposition_table::TranspositionTable,
};

#[pyfunction]
pub fn compute_volatility_batch_qsearch(
    py: Python<'_>,
    fens: Vec<String>,
    model_path: String,
) -> PyResult<Vec<i32>> {
    init_attack_tables();
    let nnue_ref = load_eval_nnue(&model_path).map_err(PyRuntimeError::new_err)?;

    let results = py.detach(move || {
        fens.par_iter()
            .map_init(
                || {
                    let tt = Arc::new(TranspositionTable::new(4));
                    let stop = Arc::new(AtomicBool::new(false));
                    SearchWorker::new(tt, nnue_ref, stop, 0)
                },

                |worker, fen| {
                    worker
                        .compute_volatility_target(fen)
                },
            )
            .collect::<Vec<i32>>()
    });

    Ok(results)
}
