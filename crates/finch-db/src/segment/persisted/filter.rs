use super::*;

impl PersistedSegment {
    /// Return up to `limit` doc_ids (ascending) that match `filter` (or all docs if `filter` is None).
    ///
    /// This uses the inverted-index prefilter allowlist when available to avoid full forward scans.
    pub fn scan_filter_ids_limit(
        &self,
        filter: Option<&FilterExpr>,
        deleted: &roaring::RoaringTreemap,
        limit: usize,
    ) -> ZResult<Vec<u64>> {
        const FETCH_BATCH: usize = 512;

        if limit == 0 {
            return Ok(Vec::new());
        }

        let (allowlist, exact) = match filter {
            None => (None, true),
            Some(expr) => {
                let plan = self.invert_prefilter_plan(expr)?;
                (plan.allowlist, plan.exact)
            }
        };

        let mut out: Vec<u64> = Vec::new();

        // Exact allowlist: no forward fetch needed.
        if exact {
            if let Some(al) = allowlist.as_ref() {
                for doc_id in al.iter() {
                    if deleted.contains(doc_id) {
                        continue;
                    }
                    out.push(doc_id);
                    if out.len() >= limit {
                        break;
                    }
                }
                return Ok(out);
            }

            // No allowlist: walk forward store doc_ids (do not assume contiguous ranges).
            for doc_id in self.forward_store.read().all_doc_ids() {
                if deleted.contains(doc_id) {
                    continue;
                }
                out.push(doc_id);
                if out.len() >= limit {
                    break;
                }
            }
            return Ok(out);
        }

        // Non-exact allowlist: fetch + evaluate only those candidates.
        let mut batch_ids: Vec<u64> = Vec::with_capacity(FETCH_BATCH);
        let needs_row_id = filter.is_some_and(filter_expr_uses_local_row_id);
        let forward_for_row_id = if needs_row_id {
            Some(self.forward_store.read().clone())
        } else {
            None
        };

        let flush_batch = |ids: &mut Vec<u64>, out: &mut Vec<u64>| -> ZResult<()> {
            if ids.is_empty() || out.len() >= limit {
                ids.clear();
                return Ok(());
            }
            let docs = self.fetch_docs(ids)?;
            for (doc_id, maybe_doc) in ids.iter().zip(docs.iter()) {
                if out.len() >= limit {
                    break;
                }
                if deleted.contains(*doc_id) {
                    continue;
                }
                let Some(doc) = maybe_doc else {
                    continue;
                };
                if let Some(expr) = filter {
                    let row_id = forward_for_row_id
                        .as_ref()
                        .and_then(|f| f.row_index_of_doc_id(*doc_id));
                    if !DocFilterEvaluator::passes(expr, doc, Some(deleted), row_id) {
                        continue;
                    }
                }
                out.push(*doc_id);
            }
            ids.clear();
            Ok(())
        };

        if let Some(al) = allowlist.as_ref() {
            for doc_id in al.iter() {
                if deleted.contains(doc_id) {
                    continue;
                }
                batch_ids.push(doc_id);
                if batch_ids.len() >= FETCH_BATCH {
                    flush_batch(&mut batch_ids, &mut out)?;
                    if out.len() >= limit {
                        break;
                    }
                }
            }
            flush_batch(&mut batch_ids, &mut out)?;
            return Ok(out);
        }

        // No allowlist: scan forward store doc_ids in batches (do not assume contiguous ranges).
        for doc_id in self.forward_store.read().all_doc_ids() {
            if deleted.contains(doc_id) {
                continue;
            }
            batch_ids.push(doc_id);
            if batch_ids.len() >= FETCH_BATCH {
                flush_batch(&mut batch_ids, &mut out)?;
                if out.len() >= limit {
                    break;
                }
            }
        }
        flush_batch(&mut batch_ids, &mut out)?;

        Ok(out)
    }

    pub(super) fn invert_prefilter_plan(&self, expr: &FilterExpr) -> ZResult<InvertPrefilterPlan> {
        // Build a conservative prefilter allowlist:
        // - For AND: intersect whatever child allowlists we can compute.
        // - For OR: only safe if we can compute BOTH child allowlists (union).
        // - Leaf: supports `=` and `IN` on inverted-index fields.
        fn plan_for(
            expr: &FilterExpr,
            lookup_eq: &dyn Fn(&str, &Value) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_lt: &dyn Fn(&str, &Value, bool) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_gt: &dyn Fn(&str, &Value, bool) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_prefix: &dyn Fn(&str, &str) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_suffix: &dyn Fn(&str, &str) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_array_len: &dyn Fn(
                &str,
                finch_types::CompareOp,
                u32,
            ) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_is_null: &dyn Fn(&str) -> ZResult<Option<roaring::RoaringTreemap>>,
            lookup_is_not_null: &dyn Fn(&str) -> ZResult<Option<roaring::RoaringTreemap>>,
        ) -> ZResult<InvertPrefilterPlan> {
            match expr {
                FilterExpr::AlwaysTrue => Ok(InvertPrefilterPlan {
                    allowlist: None,
                    exact: true,
                }),
                FilterExpr::AlwaysFalse => Ok(InvertPrefilterPlan {
                    allowlist: Some(roaring::RoaringTreemap::new()),
                    exact: true,
                }),
                FilterExpr::IsNull(field) => {
                    let Some(bm) = lookup_is_null(field)? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan {
                        allowlist: Some(bm),
                        exact: true,
                    })
                }
                FilterExpr::IsNotNull(field) => {
                    let Some(bm) = lookup_is_not_null(field)? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan {
                        allowlist: Some(bm),
                        exact: true,
                    })
                }
                FilterExpr::Compare { field, op, value } => match op {
                    finch_types::CompareOp::Equal => {
                        let Some(bm) = lookup_eq(field, value)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        Ok(InvertPrefilterPlan {
                            allowlist: Some(bm),
                            exact: true,
                        })
                    }
                    finch_types::CompareOp::LessThan => {
                        let Some(bm) = lookup_lt(field, value, false)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        Ok(InvertPrefilterPlan {
                            allowlist: Some(bm),
                            exact: true,
                        })
                    }
                    finch_types::CompareOp::LessEqual => {
                        let Some(bm) = lookup_lt(field, value, true)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        Ok(InvertPrefilterPlan {
                            allowlist: Some(bm),
                            exact: true,
                        })
                    }
                    finch_types::CompareOp::GreaterThan => {
                        let Some(bm) = lookup_gt(field, value, false)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        Ok(InvertPrefilterPlan {
                            allowlist: Some(bm),
                            exact: true,
                        })
                    }
                    finch_types::CompareOp::GreaterEqual => {
                        let Some(bm) = lookup_gt(field, value, true)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        Ok(InvertPrefilterPlan {
                            allowlist: Some(bm),
                            exact: true,
                        })
                    }
                    finch_types::CompareOp::NotEqual => Ok(InvertPrefilterPlan::none()),
                },
                FilterExpr::ArrayLengthCompare { field, op, len } => {
                    let Some(bm) = lookup_array_len(field, *op, *len)? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan {
                        allowlist: Some(bm),
                        exact: true,
                    })
                }
                FilterExpr::HasPrefix { field, prefix } => {
                    let Some(bm) = lookup_prefix(field, prefix.as_str())? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan {
                        allowlist: Some(bm),
                        exact: true,
                    })
                }
                FilterExpr::HasSuffix { field, suffix } => {
                    let Some(bm) = lookup_suffix(field, suffix.as_str())? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan {
                        allowlist: Some(bm),
                        exact: true,
                    })
                }
                FilterExpr::InList {
                    field,
                    values,
                    negated,
                } => {
                    if *negated {
                        return Ok(InvertPrefilterPlan::none());
                    }
                    let mut out: Option<roaring::RoaringTreemap> = None;
                    for v in values {
                        let Some(bm) = lookup_eq(field, v)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        match &mut out {
                            None => out = Some(bm),
                            Some(acc) => {
                                *acc |= bm;
                            }
                        }
                    }
                    let Some(bm) = out else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan {
                        allowlist: Some(bm),
                        exact: true,
                    })
                }
                FilterExpr::ContainAny { field, values } => {
                    let mut out: Option<roaring::RoaringTreemap> = None;
                    for v in values {
                        let Some(bm) = lookup_eq(field, v)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        match &mut out {
                            None => out = Some(bm),
                            Some(acc) => *acc |= bm,
                        }
                    }
                    let Some(bm) = out else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan {
                        allowlist: Some(bm),
                        exact: true,
                    })
                }
                FilterExpr::ContainAll { field, values } => {
                    let mut out: Option<roaring::RoaringTreemap> = None;
                    for v in values {
                        let Some(bm) = lookup_eq(field, v)? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        match &mut out {
                            None => out = Some(bm),
                            Some(acc) => *acc &= bm,
                        }
                    }
                    let Some(bm) = out else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    Ok(InvertPrefilterPlan {
                        allowlist: Some(bm),
                        exact: true,
                    })
                }
                FilterExpr::And(a, b) => {
                    let pa = plan_for(
                        a,
                        lookup_eq,
                        lookup_lt,
                        lookup_gt,
                        lookup_prefix,
                        lookup_suffix,
                        lookup_array_len,
                        lookup_is_null,
                        lookup_is_not_null,
                    )?;
                    let pb = plan_for(
                        b,
                        lookup_eq,
                        lookup_lt,
                        lookup_gt,
                        lookup_prefix,
                        lookup_suffix,
                        lookup_array_len,
                        lookup_is_null,
                        lookup_is_not_null,
                    )?;

                    let allowlist = match (pa.allowlist, pb.allowlist) {
                        (None, None) => None,
                        (Some(x), None) => Some(x),
                        (None, Some(y)) => Some(y),
                        (Some(mut x), Some(y)) => {
                            x &= y;
                            Some(x)
                        }
                    };
                    Ok(InvertPrefilterPlan {
                        allowlist,
                        exact: pa.exact && pb.exact,
                    })
                }
                FilterExpr::Or(a, b) => {
                    let pa = plan_for(
                        a,
                        lookup_eq,
                        lookup_lt,
                        lookup_gt,
                        lookup_prefix,
                        lookup_suffix,
                        lookup_array_len,
                        lookup_is_null,
                        lookup_is_not_null,
                    )?;
                    let pb = plan_for(
                        b,
                        lookup_eq,
                        lookup_lt,
                        lookup_gt,
                        lookup_prefix,
                        lookup_suffix,
                        lookup_array_len,
                        lookup_is_null,
                        lookup_is_not_null,
                    )?;
                    match (pa.allowlist, pb.allowlist) {
                        (Some(mut x), Some(y)) => {
                            x |= y;
                            Ok(InvertPrefilterPlan {
                                allowlist: Some(x),
                                exact: pa.exact && pb.exact,
                            })
                        }
                        _ => Ok(InvertPrefilterPlan::none()),
                    }
                }
                FilterExpr::LikePattern { field, pattern } => {
                    // invert supports at most one '%' and no '_' for pushdown.
                    // Without extended wildcard, '%' must be at the end (prefix match).
                    fn scan_like(pat: &str) -> (usize, usize, Option<usize>) {
                        let mut percent_count = 0usize;
                        let mut underscore_count = 0usize;
                        let mut percent_loc: Option<usize> = None;
                        let bytes = pat.as_bytes();
                        let mut i = 0usize;
                        while i < bytes.len() {
                            let c = bytes[i];
                            if c == b'\\' {
                                i += 2;
                                continue;
                            }
                            if c == b'%' {
                                percent_count += 1;
                                percent_loc = Some(i);
                            } else if c == b'_' {
                                underscore_count += 1;
                            }
                            i += 1;
                        }
                        (percent_count, underscore_count, percent_loc)
                    }

                    fn unescape(pat: &str) -> String {
                        let bytes = pat.as_bytes();
                        let mut out = Vec::with_capacity(bytes.len());
                        let mut i = 0usize;
                        while i < bytes.len() {
                            if bytes[i] == b'\\' {
                                if i + 1 < bytes.len() {
                                    out.push(bytes[i + 1]);
                                    i += 2;
                                } else {
                                    i += 1;
                                }
                            } else {
                                out.push(bytes[i]);
                                i += 1;
                            }
                        }
                        String::from_utf8_lossy(&out).to_string()
                    }

                    let (pc, uc, ploc) = scan_like(pattern);
                    if pc > 1 || uc > 0 {
                        return Ok(InvertPrefilterPlan::none());
                    }

                    if pc == 0 {
                        // No wildcard => equality.
                        let unescaped = unescape(pattern);
                        let Some(bm) = lookup_eq(field, &Value::String(unescaped))? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        return Ok(InvertPrefilterPlan {
                            allowlist: Some(bm),
                            exact: true,
                        });
                    }

                    let Some(loc) = ploc else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    let (lhs, rhs) = pattern.split_at(loc);
                    let rhs = &rhs[1..]; // skip '%'
                    let lhs = unescape(lhs);
                    let rhs = unescape(rhs);

                    // Suffix-only: %xyz
                    if loc == 0 {
                        let Some(bm) = lookup_suffix(field, rhs.as_str())? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        return Ok(InvertPrefilterPlan {
                            allowlist: Some(bm),
                            exact: true,
                        });
                    }

                    // Prefix-only: xyz%
                    if loc == pattern.len() - 1 {
                        let Some(bm) = lookup_prefix(field, lhs.as_str())? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        return Ok(InvertPrefilterPlan {
                            allowlist: Some(bm),
                            exact: true,
                        });
                    }

                    // Infix: abc%xyz => prefix AND suffix (requires extended wildcard).
                    let Some(bm_prefix) = lookup_prefix(field, lhs.as_str())? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    let Some(bm_suffix) = lookup_suffix(field, rhs.as_str())? else {
                        return Ok(InvertPrefilterPlan::none());
                    };
                    let mut bm = bm_prefix;
                    bm &= bm_suffix;
                    Ok(InvertPrefilterPlan {
                        allowlist: Some(bm),
                        exact: true,
                    })
                }
                _ => Ok(InvertPrefilterPlan::none()),
            }
        }

        let lookup_eq = |field: &str, value: &Value| -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else {
                return Ok(None);
            };
            let Some(norm) = idx.normalize_value(value) else {
                return Ok(None);
            };
            idx.lookup_eq(&norm).map(Some)
        };

        // if a range prefilter would match a very large portion of
        // the segment, skip building the allowlist and fall back to forward
        // filtering instead.
        let cfg = crate::config::global_config();
        // use the segment's logical row count, not the doc_id span
        // (doc_ids may be sparse after deletes / compaction).
        let total_docs = self.doc_count;
        let threshold_hits =
            ((total_docs as f64) * (cfg.invert_to_forward_scan_ratio as f64)).ceil() as u64;
        let max_range_hits = Some(threshold_hits.saturating_sub(1));

        let lookup_lt = |field: &str,
                         value: &Value,
                         include_eq: bool|
         -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else {
                return Ok(None);
            };
            let Some(norm) = idx.normalize_value(value) else {
                return Ok(None);
            };
            idx.lookup_lt_bounded(&norm, include_eq, max_range_hits)
                .or(Ok(None))
        };

        let lookup_gt = |field: &str,
                         value: &Value,
                         include_eq: bool|
         -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else {
                return Ok(None);
            };
            let Some(norm) = idx.normalize_value(value) else {
                return Ok(None);
            };
            idx.lookup_gt_bounded(&norm, include_eq, max_range_hits)
                .or(Ok(None))
        };

        let lookup_prefix =
            |field: &str, prefix: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
                let invert = self.invert_indexes.read();
                let Some(idx) = invert.get(field) else {
                    return Ok(None);
                };
                match idx.lookup_prefix(prefix) {
                    Ok(bm) => Ok(Some(bm)),
                    Err(_) => Ok(None),
                }
            };

        let lookup_suffix =
            |field: &str, suffix: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
                let invert = self.invert_indexes.read();
                let Some(idx) = invert.get(field) else {
                    return Ok(None);
                };
                match idx.lookup_suffix(suffix) {
                    Ok(bm) => Ok(Some(bm)),
                    Err(_) => Ok(None),
                }
            };

        let lookup_array_len = |field: &str,
                                op: finch_types::CompareOp,
                                len: u32|
         -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else {
                return Ok(None);
            };
            match op {
                finch_types::CompareOp::Equal => idx.lookup_array_len_eq(len).map(Some),
                // ratio_rule does not apply to function-call LHS like
                // `array_length(field) <op> N`; keep the inverted lookup unbounded.
                finch_types::CompareOp::LessThan => idx
                    .lookup_array_len_lt_bounded(len, false, None)
                    .or(Ok(None)),
                finch_types::CompareOp::LessEqual => idx
                    .lookup_array_len_lt_bounded(len, true, None)
                    .or(Ok(None)),
                finch_types::CompareOp::GreaterThan => idx
                    .lookup_array_len_gt_bounded(len, false, None)
                    .or(Ok(None)),
                finch_types::CompareOp::GreaterEqual => idx
                    .lookup_array_len_gt_bounded(len, true, None)
                    .or(Ok(None)),
                finch_types::CompareOp::NotEqual => Ok(None),
            }
        };

        let lookup_is_null = |field: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else {
                return Ok(None);
            };
            idx.lookup_is_null().map(Some)
        };

        let lookup_is_not_null = |field: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
            let invert = self.invert_indexes.read();
            let Some(idx) = invert.get(field) else {
                return Ok(None);
            };
            idx.lookup_is_not_null().map(Some)
        };

        plan_for(
            expr,
            &lookup_eq,
            &lookup_lt,
            &lookup_gt,
            &lookup_prefix,
            &lookup_suffix,
            &lookup_array_len,
            &lookup_is_null,
            &lookup_is_not_null,
        )
    }
}
