use super::*;

/// Applies analyzer-style rewrites after schema validation.
///
/// Rewriting after validation preserves every field reference needed by the
/// validator.
pub fn rewrite_expressions(expr: FilterExpr) -> FilterExpr {
    fn simplify_not(inner: FilterExpr) -> FilterExpr {
        match inner {
            FilterExpr::AlwaysTrue => FilterExpr::AlwaysFalse,
            FilterExpr::AlwaysFalse => FilterExpr::AlwaysTrue,
            FilterExpr::IsNull(f) => FilterExpr::IsNotNull(f),
            FilterExpr::IsNotNull(f) => FilterExpr::IsNull(f),
            other => FilterExpr::Not(Box::new(other)),
        }
    }

    fn simplify_and(a: FilterExpr, b: FilterExpr) -> FilterExpr {
        match (a, b) {
            (FilterExpr::AlwaysFalse, _) | (_, FilterExpr::AlwaysFalse) => FilterExpr::AlwaysFalse,
            (FilterExpr::AlwaysTrue, x) | (x, FilterExpr::AlwaysTrue) => x,
            (x, y) => FilterExpr::And(Box::new(x), Box::new(y)),
        }
    }

    fn simplify_or(a: FilterExpr, b: FilterExpr) -> FilterExpr {
        match (a, b) {
            (FilterExpr::AlwaysTrue, _) | (_, FilterExpr::AlwaysTrue) => FilterExpr::AlwaysTrue,
            (FilterExpr::AlwaysFalse, x) | (x, FilterExpr::AlwaysFalse) => x,
            (x, y) => FilterExpr::Or(Box::new(x), Box::new(y)),
        }
    }

    fn fold_or(mut terms: Vec<FilterExpr>) -> FilterExpr {
        if terms.is_empty() {
            return FilterExpr::AlwaysFalse;
        }
        let first = terms.remove(0);
        terms.into_iter().fold(first, |acc, t| simplify_or(acc, t))
    }

    fn collect_or_terms(expr: FilterExpr, out: &mut Vec<FilterExpr>) {
        match expr {
            FilterExpr::Or(a, b) => {
                collect_or_terms(*a, out);
                collect_or_terms(*b, out);
            }
            other => out.push(other),
        }
    }

    /// (EqualOrRewriteRule): rewrite sequences of `field = v` or
    /// `field != v` under OR into `IN` / `NOT IN` forms.
    ///
    /// This is implemented as a *top-level OR flatten + single sequential pass*
    /// Uses DFS traversal across nested OR nodes.
    fn rewrite_eq_or(expr: FilterExpr) -> FilterExpr {
        fn push_unique(dst: &mut Vec<Value>, v: &Value) {
            if !dst.contains(v) {
                dst.push(v.clone());
            }
        }

        fn merge_terms_reference_style(terms: Vec<FilterExpr>) -> Vec<FilterExpr> {
            let mut out: Vec<FilterExpr> = Vec::with_capacity(terms.len());
            let mut cur_pos: Option<usize> = None;

            for term in terms {
                let (field, negated, cur_value) = match &term {
                    FilterExpr::Compare {
                        field,
                        op: CompareOp::Equal,
                        value,
                    } => (field.as_str(), false, Some(value)),
                    FilterExpr::Compare {
                        field,
                        op: CompareOp::NotEqual,
                        value,
                    } => (field.as_str(), true, Some(value)),
                    _ => {
                        out.push(term);
                        // do not reset accumulator for non =/!= nodes.
                        continue;
                    }
                };

                match cur_pos {
                    None => {
                        out.push(term);
                        cur_pos = Some(out.len() - 1);
                    }
                    Some(pos) => {
                        let (acc_field, acc_negated, mut acc_vals) = match &out[pos] {
                            FilterExpr::Compare {
                                field,
                                op: CompareOp::Equal,
                                value,
                            } => (field.as_str(), false, vec![value.clone()]),
                            FilterExpr::Compare {
                                field,
                                op: CompareOp::NotEqual,
                                value,
                            } => (field.as_str(), true, vec![value.clone()]),
                            FilterExpr::InList {
                                field,
                                values,
                                negated,
                            } => (field.as_str(), *negated, values.clone()),
                            _ => {
                                // Shouldn't happen (cur_pos only points at prior =/!=),
                                // but fall back safely.
                                out.push(term);
                                cur_pos = Some(out.len() - 1);
                                continue;
                            }
                        };

                        if acc_field == field && acc_negated == negated {
                            let Some(v) = cur_value else {
                                out.push(term);
                                cur_pos = Some(out.len() - 1);
                                continue;
                            };
                            push_unique(&mut acc_vals, v);

                            if acc_vals.len() >= 2 {
                                out[pos] = FilterExpr::InList {
                                    field: acc_field.to_string(),
                                    values: acc_vals,
                                    negated: acc_negated,
                                };
                            }
                        } else {
                            out.push(term);
                            cur_pos = Some(out.len() - 1);
                        }
                    }
                }
            }

            out
        }

        match expr {
            FilterExpr::And(a, b) => {
                FilterExpr::And(Box::new(rewrite_eq_or(*a)), Box::new(rewrite_eq_or(*b)))
            }
            FilterExpr::Not(inner) => FilterExpr::Not(Box::new(rewrite_eq_or(*inner))),
            FilterExpr::Or(a, b) => {
                let mut terms = Vec::new();
                collect_or_terms(FilterExpr::Or(a, b), &mut terms);
                // Recurse into non-OR subtrees, then do the OR merge once.
                let terms = terms.into_iter().map(rewrite_eq_or).collect::<Vec<_>>();
                let terms = merge_terms_reference_style(terms);
                fold_or(terms)
            }
            other => other,
        }
    }

    fn rewrite_contain_and_simplify(expr: FilterExpr) -> FilterExpr {
        match expr {
            FilterExpr::And(a, b) => simplify_and(
                rewrite_contain_and_simplify(*a),
                rewrite_contain_and_simplify(*b),
            ),
            FilterExpr::Or(a, b) => simplify_or(
                rewrite_contain_and_simplify(*a),
                rewrite_contain_and_simplify(*b),
            ),
            FilterExpr::Not(inner) => {
                match *inner {
                    // (ContainRewriteRule):
                    // `not contain_all ()` evaluates to false
                    FilterExpr::ContainAll { values, .. } if values.is_empty() => {
                        FilterExpr::AlwaysFalse
                    }
                    // `not contain_any ()` rewrites to `is not null`
                    FilterExpr::ContainAny { field, values } if values.is_empty() => {
                        FilterExpr::IsNotNull(field)
                    }
                    other => simplify_not(rewrite_contain_and_simplify(other)),
                }
            }
            // (ContainRewriteRule): `contain_any()` evaluates to false.
            FilterExpr::ContainAny { values, .. } if values.is_empty() => FilterExpr::AlwaysFalse,
            // (ContainRewriteRule): `contain_all()` rewrites to `is not null`.
            FilterExpr::ContainAll { field, values } if values.is_empty() => {
                FilterExpr::IsNotNull(field)
            }
            other => other,
        }
    }

    let expr = rewrite_eq_or(expr);
    rewrite_contain_and_simplify(expr)
}
