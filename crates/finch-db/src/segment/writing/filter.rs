use super::*;

impl WritingSegment {
    pub(super) fn invert_prefilter_plan(&self, expr: &FilterExpr) -> ZResult<InvertPrefilterPlan> {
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
                    // Mirror persisted-segment pushdown rules.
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

                    if loc == 0 {
                        let Some(bm) = lookup_suffix(field, rhs.as_str())? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        return Ok(InvertPrefilterPlan {
                            allowlist: Some(bm),
                            exact: true,
                        });
                    }

                    if loc == pattern.len() - 1 {
                        let Some(bm) = lookup_prefix(field, lhs.as_str())? else {
                            return Ok(InvertPrefilterPlan::none());
                        };
                        return Ok(InvertPrefilterPlan {
                            allowlist: Some(bm),
                            exact: true,
                        });
                    }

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
            let Some(idx) = self.invert_indexes.get(field) else {
                return Ok(None);
            };
            let Some(norm) = idx.normalize_value(value) else {
                return Ok(None);
            };
            idx.lookup_eq(&norm).map(Some)
        };

        // skip large range allowlists.
        let cfg = crate::config::global_config();
        let total_docs = self.doc_count();
        let threshold_hits =
            ((total_docs as f64) * (cfg.invert_to_forward_scan_ratio as f64)).ceil() as u64;
        let max_range_hits = Some(threshold_hits.saturating_sub(1));

        let lookup_lt = |field: &str,
                         value: &Value,
                         include_eq: bool|
         -> ZResult<Option<roaring::RoaringTreemap>> {
            let Some(idx) = self.invert_indexes.get(field) else {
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
            let Some(idx) = self.invert_indexes.get(field) else {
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
                let Some(idx) = self.invert_indexes.get(field) else {
                    return Ok(None);
                };
                match idx.lookup_prefix(prefix) {
                    Ok(bm) => Ok(Some(bm)),
                    Err(_) => Ok(None),
                }
            };

        let lookup_suffix =
            |field: &str, suffix: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
                let Some(idx) = self.invert_indexes.get(field) else {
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
            let Some(idx) = self.invert_indexes.get(field) else {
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
            let Some(idx) = self.invert_indexes.get(field) else {
                return Ok(None);
            };
            idx.lookup_is_null().map(Some)
        };

        let lookup_is_not_null = |field: &str| -> ZResult<Option<roaring::RoaringTreemap>> {
            let Some(idx) = self.invert_indexes.get(field) else {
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
