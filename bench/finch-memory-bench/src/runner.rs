use super::*;

mod enterpriserag;
mod extractor;
mod official;
mod rerank;
mod stream;

pub(crate) use enterpriserag::*;
pub use enterpriserag::{
    run_enterpriserag_grep, run_enterpriserag_list_directory, run_enterpriserag_open_document,
    run_enterpriserag_search_batch, run_enterpriserag_search_one,
};
#[cfg(test)]
pub(crate) use extractor::*;
pub(crate) use extractor::{apply_prepared_extractor_with_embeddings, prepare_extractor};
pub use official::*;
pub(crate) use rerank::*;
use stream::run_memory_streams_concurrently;
pub use stream::*;

pub(crate) fn canonical_slot_part(value: &str) -> String {
    finch_memory::canonical_slot_part(value)
}
