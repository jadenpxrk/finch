use super::*;

mod apply;
mod bindings;
mod dependency_repair;
mod parse;
mod prepare;
mod repair;

#[cfg(test)]
pub(crate) use apply::apply_prepared_extractor;
pub(crate) use apply::apply_prepared_extractor_with_embeddings;
pub(crate) use bindings::*;
pub(crate) use dependency_repair::*;
pub(crate) use parse::*;
pub(crate) use prepare::*;
pub(crate) use repair::*;

#[cfg(test)]
pub(crate) fn apply_extractor(
    store: &MemoryStore,
    case: &BenchCase,
    config: &BenchmarkRunConfig,
    ingest: &IngestCaseOutput,
) -> ZResult<Vec<Value>> {
    let Some(prepared) = prepare_extractor(store, case, config)? else {
        return Ok(Vec::new());
    };
    apply_prepared_extractor(store, case, ingest, prepared)
}
