use super::*;

mod extractor;
mod official;
mod rerank;
mod stream;

#[cfg(test)]
pub(crate) use extractor::*;
use extractor::{apply_prepared_extractor, prepare_extractor};
pub use official::*;
pub(crate) use rerank::*;
use stream::run_memory_streams_concurrently;
pub use stream::*;

pub(crate) fn canonical_slot_part(value: &str) -> String {
    finch_memory::canonical_slot_part(value)
}
