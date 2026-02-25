//! SQL WHERE clause parser → FilterExpr tree

use sqlparser::ast::{BinaryOperator, Expr, UnaryOperator, Value as SqlValue};
use sqlparser::dialect::MySqlDialect;
use sqlparser::parser::Parser;
use finch_types::{CollectionSchema, CompareOp, DataType, Status, Value, ZResult};
use regex::RegexBuilder;

/// A filter expression tree
#[derive(Debug, Clone)]
pub enum FilterExpr {
    /// field op literal
    Compare { field: String, op: CompareOp, value: Value },
    /// expr AND expr
    And(Box<FilterExpr>, Box<FilterExpr>),
    /// expr OR expr
    Or(Box<FilterExpr>, Box<FilterExpr>),
    /// NOT expr
    Not(Box<FilterExpr>),
    /// IS NULL
    IsNull(String),
    /// IS NOT NULL
    IsNotNull(String),
    /// field IN (v1, v2, ...)
    InList { field: String, values: Vec<Value>, negated: bool },
    /// field contains all values in list
    ContainAll { field: String, values: Vec<Value> },
    /// field contains any value in list
    ContainAny { field: String, values: Vec<Value> },
    /// string field matched by SQL LIKE pattern (`%` and `_`)
    LikePattern { field: String, pattern: String },
    /// string field starts with prefix
    HasPrefix { field: String, prefix: String },
    /// string field ends with suffix
    HasSuffix { field: String, suffix: String },
    /// Compare array_length(field) against an integer
    ArrayLengthCompare { field: String, op: CompareOp, len: u32 },
    /// always true
    AlwaysTrue,
    /// always false
    AlwaysFalse,
}

/// Parse a SQL WHERE expression string into a FilterExpr tree
pub fn parse_filter(sql: &str) -> ZResult<FilterExpr> {
    if sql.trim().is_empty() {
        return Ok(FilterExpr::AlwaysTrue);
    }

    reject_zvec_unsupported_syntax(sql)?;

    let normalized_sql =
        normalize_zvec_string_escapes(&rewrite_contain_ops(&normalize_zvec_identifier_quoting(sql)));

    // Wrap in a full SELECT statement so sqlparser can parse it
    let stmt = format!("SELECT * FROM t WHERE {}", normalized_sql);
    let dialect = MySqlDialect {};
    let ast = Parser::parse_sql(&dialect, &stmt)
        .map_err(|e| Status::invalid_argument(format!("SQL parse error: {}", e)))?;

    if ast.is_empty() {
        return Ok(FilterExpr::AlwaysTrue);
    }

    if let sqlparser::ast::Statement::Query(q) = &ast[0] {
        if let sqlparser::ast::SetExpr::Select(sel) = q.body.as_ref() {
            if let Some(where_expr) = &sel.selection {
                return convert_expr(where_expr);
            }
        }
    }

    Ok(FilterExpr::AlwaysTrue)
}

/// zvec dialect parity: reject syntax that sqlparser accepts but zvec's lexer/parser does not.
fn reject_zvec_unsupported_syntax(sql: &str) -> ZResult<()> {
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Mode {
        Normal,
        Single,
        Double,
    }

    let chars: Vec<char> = sql.chars().collect();
    let mut mode = Mode::Normal;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        match mode {
            Mode::Normal => match c {
                '\'' => {
                    mode = Mode::Single;
                    i += 1;
                    continue;
                }
                '"' => {
                    mode = Mode::Double;
                    i += 1;
                    continue;
                }
                '`' => {
                    return Err(Status::invalid_argument(
                        "zvec dialect does not support backtick-quoted identifiers",
                    ));
                }
                '=' => {
                    if i + 1 < chars.len() && chars[i + 1] == '=' {
                        return Err(Status::invalid_argument(
                            "zvec dialect does not support '=='; use '='",
                        ));
                    }
                }
                '<' => {
                    if i + 1 < chars.len() && chars[i + 1] == '>' {
                        return Err(Status::invalid_argument(
                            "zvec dialect does not support '<>'; use '!='",
                        ));
                    }
                }
                _ => {
                    // zvec dialect parity: CONTAIN_* is an infix operator, not a function call.
                    // Reject `contain_any(...)` / `contain_all(...)` in user input.
                    if c.is_ascii_alphabetic() || c == '_' {
                        let start = i;
                        let mut end = i + 1;
                        while end < chars.len()
                            && (chars[end].is_ascii_alphanumeric() || chars[end] == '_')
                        {
                            end += 1;
                        }
                        let word: String = chars[start..end].iter().collect();
                        let word = word.to_ascii_lowercase();
                        if word == "contain_any" || word == "contain_all" {
                            let mut k = end;
                            while k < chars.len() && chars[k].is_ascii_whitespace() {
                                k += 1;
                            }
                            if k < chars.len() && chars[k] == '(' {
                                // Distinguish infix operator vs function call:
                                // - Allowed infix: <ident> CONTAIN_ANY (...)
                                // - Rejected func: contain_any(...)
                                let mut p = start;
                                while p > 0 && chars[p - 1].is_ascii_whitespace() {
                                    p -= 1;
                                }
                                let prev_sig = if p == 0 { None } else { Some(chars[p - 1]) };
                                let looks_like_infix = matches!(
                                    prev_sig,
                                    Some(ch) if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-'
                                );
                                if looks_like_infix {
                                    // Infix operator form is supported by zvec; Finch rewrites it later.
                                    i = end;
                                    continue;
                                }
                                return Err(Status::invalid_argument(
                                    "zvec dialect does not support CONTAIN_* function calls; use infix: <field> CONTAIN_ANY (...)",
                                ));
                            }
                        }

                        i = end;
                        continue;
                    }
                }
            },
            Mode::Single => {
                if c == '\\' {
                    // Skip escaped character.
                    i = (i + 2).min(chars.len());
                    continue;
                }
                if c == '\'' {
                    // SQL standard escaping: '' inside '...'
                    if i + 1 < chars.len() && chars[i + 1] == '\'' {
                        i += 2;
                        continue;
                    }
                    mode = Mode::Normal;
                }
            }
            Mode::Double => {
                if c == '\\' {
                    i = (i + 2).min(chars.len());
                    continue;
                }
                if c == '"' {
                    if i + 1 < chars.len() && chars[i + 1] == '"' {
                        i += 2;
                        continue;
                    }
                    mode = Mode::Normal;
                }
            }
        }
        i += 1;
    }
    Ok(())
}

fn rewrite_contain_ops(input: &str) -> String {
    // Compatibility: accept infix syntax:
    //   field CONTAIN_ANY (v1, v2)
    //   field NOT CONTAIN_ALL (v1)
    // sqlparser parses function calls more reliably, so rewrite to:
    //   contain_any(field, v1, v2)
    //   NOT contain_all(field, v1)
    let re = RegexBuilder::new(
        r"(?i)(`[^`]+`|[A-Za-z0-9_][A-Za-z0-9_\.\-]*)\s+(NOT\s+)?(CONTAIN_ALL|CONTAIN_ANY)\s*\(",
    )
    .build()
    .expect("valid contain rewrite regex");

    re.replace_all(input, |caps: &regex::Captures<'_>| {
        let field = caps.get(1).map(|m| m.as_str()).unwrap_or_default();
        let has_not = caps.get(2).is_some();
        let func = caps
            .get(3)
            .map(|m| m.as_str().to_ascii_lowercase())
            .unwrap_or_else(|| "contain_any".to_string());
        let m = caps.get(0).expect("match exists");
        let mut i = m.end();
        while i < input.len() && input.as_bytes()[i].is_ascii_whitespace() {
            i += 1;
        }
        let is_empty_list = i < input.len() && input.as_bytes()[i] == b')';
        if has_not {
            if is_empty_list {
                format!("NOT {}({}", func, field)
            } else {
                format!("NOT {}({}, ", func, field)
            }
        } else {
            if is_empty_list {
                format!("{}({}", func, field)
            } else {
                format!("{}({}, ", func, field)
            }
        }
    })
    .to_string()
}

/// zvec parity: allow "loose" field identifiers in filters (not strict SQL identifiers),
/// notably leading digits and `-` (dash) characters.
///
/// sqlparser parses these as arithmetic unless quoted, so we normalize them to
/// backtick-quoted identifiers (MySQL-style) outside of string literals.
fn normalize_zvec_identifier_quoting(sql: &str) -> String {
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Mode {
        Normal,
        Single,
        Double,
        Backtick,
    }

    fn is_ident_char(c: char) -> bool {
        c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')
    }

    fn is_zvec_keyword_ident(token: &str) -> bool {
        // zvec's SQL lexer/parser allows SQL keywords to be used as identifiers
        // (see `regular_id` alternatives in zvec's SQLParser.g4). sqlparser does
        // not, so we selectively quote these only when they appear in identifier
        // positions (LHS of relation expr, or function-arg identifiers).
        matches!(
            token.to_ascii_lowercase().as_str(),
            "or"
                | "and"
                | "not"
                | "in"
                | "between"
                | "like"
                | "where"
                | "select"
                | "as"
                | "by"
                | "order"
                | "asc"
                | "desc"
                | "limit"
        )
    }

    fn looks_like_identifier_context(chars: &[char], start: usize, end: usize) -> bool {
        // Best-effort context detection:
        // - LHS of relation expr: <ident> (=|!=|<|<=|>|>=|IN|LIKE|IS|CONTAIN_*) ...
        // - Function arg ident: func( <ident> , ...) or func( <ident> )

        // Previous significant character.
        let mut j = start;
        while j > 0 {
            let pj = chars[j - 1];
            if pj.is_ascii_whitespace() {
                j -= 1;
                continue;
            }
            break;
        }
        let prev_sig = if j == 0 { None } else { Some(chars[j - 1]) };

        // Previous word token (letters/underscores), used to distinguish keyword
        // operators like `NOT IN` from keyword identifiers like `not = 1`.
        let prev_word = {
            let mut p = j;
            // Skip punctuation like ')', '=', etc.
            while p > 0 && !chars[p - 1].is_ascii_alphabetic() && chars[p - 1] != '_' {
                if chars[p - 1].is_ascii_whitespace() {
                    break;
                }
                p -= 1;
            }
            let mut w_end = p;
            while w_end > 0 && (chars[w_end - 1].is_ascii_alphabetic() || chars[w_end - 1] == '_') {
                w_end -= 1;
            }
            if w_end < p {
                let w: String = chars[w_end..p].iter().collect();
                Some(w.to_ascii_lowercase())
            } else {
                None
            }
        };

        // Next significant character.
        let mut k = end;
        while k < chars.len() && chars[k].is_ascii_whitespace() {
            k += 1;
        }
        let next_sig = if k < chars.len() { Some(chars[k]) } else { None };

        // Function arg: (ident, ...) or (ident)
        if matches!(prev_sig, None | Some('(') | Some(',')) && matches!(next_sig, Some(',') | Some(')')) {
            return true;
        }

        // Keyword identifiers are only possible at the start of a relation expr,
        // not in operator positions like `age NOT IN (...)`.
        let start_of_subexpr = matches!(prev_sig, None | Some('(') | Some(','))
            || matches!(prev_word.as_deref(), Some("and") | Some("or"));

        if !start_of_subexpr {
            return false;
        }

        // LHS: followed by a comparison operator char.
        if matches!(next_sig, Some('=') | Some('<') | Some('>') | Some('!')) {
            return true;
        }

        // LHS: followed by keyword operators (IN/LIKE/IS/CONTAIN_*).
        if matches!(next_sig, Some(c) if c.is_ascii_alphabetic() || c == '_') {
            let mut w_end = k;
            while w_end < chars.len() {
                let c = chars[w_end];
                if c.is_ascii_alphabetic() || c == '_' {
                    w_end += 1;
                } else {
                    break;
                }
            }
            let word: String = chars[k..w_end].iter().collect();
            match word.to_ascii_lowercase().as_str() {
                "in" | "like" | "is" | "contain_all" | "contain_any" => return true,
                _ => {}
            }
        }

        false
    }

    fn should_quote_ident(token: &str) -> bool {
        if token.is_empty() {
            return false;
        }
        let first = token.chars().next().unwrap();
        let has_alpha_or_underscore = token.chars().any(|c| c.is_ascii_alphabetic() || c == '_');
        if !has_alpha_or_underscore {
            // Pure numbers (or punctuation) are literals, not identifiers.
            return false;
        }
        first.is_ascii_digit() || token.contains('-')
    }

    let chars: Vec<char> = sql.chars().collect();
    let mut out = String::with_capacity(sql.len());
    let mut mode = Mode::Normal;
    let mut i = 0usize;

    while i < chars.len() {
        let c = chars[i];
        match mode {
            Mode::Normal => {
                if c == '\'' {
                    out.push(c);
                    mode = Mode::Single;
                    i += 1;
                    continue;
                }
                if c == '"' {
                    out.push(c);
                    mode = Mode::Double;
                    i += 1;
                    continue;
                }
                if c == '`' {
                    out.push(c);
                    mode = Mode::Backtick;
                    i += 1;
                    continue;
                }

                if is_ident_char(c) {
                    let start = i;
                    let mut end = i + 1;
                    while end < chars.len() && is_ident_char(chars[end]) {
                        end += 1;
                    }
                    let token: String = chars[start..end].iter().collect();
                    let quote = if should_quote_ident(&token) {
                        true
                    } else if is_zvec_keyword_ident(&token) {
                        looks_like_identifier_context(&chars, start, end)
                    } else {
                        false
                    };

                    if quote {
                        out.push('`');
                        out.push_str(&token);
                        out.push('`');
                    } else {
                        out.push_str(&token);
                    }
                    i = end;
                    continue;
                }

                out.push(c);
                i += 1;
            }
            Mode::Single => {
                out.push(c);
                i += 1;
                if c == '\\' {
                    if i < chars.len() {
                        out.push(chars[i]);
                        i += 1;
                    }
                    continue;
                }
                if c == '\'' {
                    mode = Mode::Normal;
                }
            }
            Mode::Double => {
                out.push(c);
                i += 1;
                if c == '\\' {
                    if i < chars.len() {
                        out.push(chars[i]);
                        i += 1;
                    }
                    continue;
                }
                if c == '"' {
                    mode = Mode::Normal;
                }
            }
            Mode::Backtick => {
                out.push(c);
                i += 1;
                if c == '`' {
                    mode = Mode::Normal;
                }
            }
        }
    }

    out
}

/// zvec parity: allow C-style escaping for quotes inside SQL string literals:
/// - in single-quoted strings: `\'` is treated as a literal `'` (rewritten as `''`)
/// - in double-quoted strings: `\"` is treated as a literal `"` and the string is
///   normalized to a single-quoted SQL string (zvec accepts `"`-quoted strings)
///
/// Other backslash sequences (notably `\%` / `\_` for LIKE) are preserved.
fn normalize_zvec_string_escapes(sql: &str) -> String {
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Mode {
        Normal,
        Single,
        DoubleToSingle,
    }

    let chars: Vec<char> = sql.chars().collect();
    let mut out = String::with_capacity(sql.len());
    let mut mode = Mode::Normal;
    let mut i = 0usize;

    while i < chars.len() {
        let c = chars[i];
        match mode {
            Mode::Normal => {
                if c == '\'' {
                    out.push('\'');
                    mode = Mode::Single;
                    i += 1;
                    continue;
                }
                if c == '"' {
                    // zvec parity: treat `"`-quoted strings as string literals, but normalize to
                    // single quotes so sqlparser's GenericDialect can parse them as values.
                    out.push('\'');
                    mode = Mode::DoubleToSingle;
                    i += 1;
                    continue;
                }
                out.push(c);
                i += 1;
            }
            Mode::Single => {
                if c == '\\' {
                    if i + 1 < chars.len() && chars[i + 1] == '\'' {
                        out.push('\'');
                        out.push('\'');
                        i += 2;
                        continue;
                    }
                    // zvec parity: preserve backslashes in string values (except for explicit quote escapes).
                    // MySqlDialect will unescape backslashes in string literals, so emit `\\` to keep a
                    // literal `\` in the parsed value.
                    if i + 1 < chars.len() && chars[i + 1] == '"' {
                        // Allow \" -> " (zvec parity; used in tests).
                        out.push('\\');
                    } else {
                        out.push('\\');
                        out.push('\\');
                    }
                    i += 1;
                    continue;
                }
                if c == '\'' {
                    if i + 1 < chars.len() && chars[i + 1] == '\'' {
                        out.push('\'');
                        out.push('\'');
                        i += 2;
                        continue;
                    }
                    out.push('\'');
                    mode = Mode::Normal;
                    i += 1;
                    continue;
                }
                out.push(c);
                i += 1;
            }
            Mode::DoubleToSingle => {
                // We are inside an original `"..."` string, but we emit SQL single-quoted output.
                if c == '\\' {
                    if i + 1 < chars.len() && chars[i + 1] == '"' {
                        out.push('"');
                        i += 2;
                        continue;
                    }
                    if i + 1 < chars.len() && chars[i + 1] == '\'' {
                        // Treat `\'` as a literal `'` in the source (zvec parity), but escape it
                        // for SQL single-quoted output.
                        out.push('\'');
                        out.push('\'');
                        i += 2;
                        continue;
                    }
                    // Preserve other backslash sequences through MySqlDialect string parsing.
                    out.push('\\');
                    out.push('\\');
                    i += 1;
                    continue;
                }
                if c == '\'' {
                    // Escape embedded single quote in single-quoted output.
                    out.push('\'');
                    out.push('\'');
                    i += 1;
                    continue;
                }
                if c == '"' {
                    if i + 1 < chars.len() && chars[i + 1] == '"' {
                        // `""` inside a `"`-quoted string means a literal `"`.
                        out.push('"');
                        i += 2;
                        continue;
                    }
                    // End of original double-quoted literal.
                    out.push('\'');
                    mode = Mode::Normal;
                    i += 1;
                    continue;
                }
                out.push(c);
                i += 1;
            }
        }
    }

    out
}

/// zvec parity: apply analyzer-style rewrites/simplifications after schema
/// validation.
///
/// Important: call this *after* `validate_filter_expr()` so we don't erase field
/// references that validation depends on.
pub fn rewrite_for_zvec_parity(expr: FilterExpr) -> FilterExpr {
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

    /// zvec parity (EqualOrRewriteRule): rewrite sequences of `field = v` or
    /// `field != v` under OR into `IN` / `NOT IN` forms.
    ///
    /// This is implemented as a *top-level OR flatten + single sequential pass*
    /// to match zvec's DFS behavior across nested OR nodes.
    fn rewrite_eq_or(expr: FilterExpr) -> FilterExpr {
        fn push_unique(dst: &mut Vec<Value>, v: &Value) {
            if !dst.contains(v) {
                dst.push(v.clone());
            }
        }

        fn merge_terms_zvec_style(terms: Vec<FilterExpr>) -> Vec<FilterExpr> {
            let mut out: Vec<FilterExpr> = Vec::with_capacity(terms.len());
            let mut cur_pos: Option<usize> = None;

            for term in terms {
                let (field, negated, cur_value) = match &term {
                    FilterExpr::Compare { field, op: CompareOp::Equal, value } => {
                        (field.as_str(), false, Some(value))
                    }
                    FilterExpr::Compare { field, op: CompareOp::NotEqual, value } => {
                        (field.as_str(), true, Some(value))
                    }
                    _ => {
                        out.push(term);
                        // zvec behavior: do not reset accumulator for non =/!= nodes.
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
                            FilterExpr::Compare { field, op: CompareOp::Equal, value } => {
                                (field.as_str(), false, vec![value.clone()])
                            }
                            FilterExpr::Compare { field, op: CompareOp::NotEqual, value } => {
                                (field.as_str(), true, vec![value.clone()])
                            }
                            FilterExpr::InList { field, values, negated } => {
                                (field.as_str(), *negated, values.clone())
                            }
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
            FilterExpr::And(a, b) => FilterExpr::And(
                Box::new(rewrite_eq_or(*a)),
                Box::new(rewrite_eq_or(*b)),
            ),
            FilterExpr::Not(inner) => FilterExpr::Not(Box::new(rewrite_eq_or(*inner))),
            FilterExpr::Or(a, b) => {
                let mut terms = Vec::new();
                collect_or_terms(FilterExpr::Or(a, b), &mut terms);
                // Recurse into non-OR subtrees, then do the OR merge once.
                let terms = terms.into_iter().map(rewrite_eq_or).collect::<Vec<_>>();
                let terms = merge_terms_zvec_style(terms);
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
                    // zvec parity (ContainRewriteRule):
                    // `not contain_all ()` evaluates to false
                    FilterExpr::ContainAll { values, .. } if values.is_empty() => FilterExpr::AlwaysFalse,
                    // `not contain_any ()` rewrites to `is not null`
                    FilterExpr::ContainAny { field, values } if values.is_empty() => FilterExpr::IsNotNull(field),
                    other => simplify_not(rewrite_contain_and_simplify(other)),
                }
            }
            // zvec parity (ContainRewriteRule): `contain_any()` evaluates to false.
            FilterExpr::ContainAny { values, .. } if values.is_empty() => FilterExpr::AlwaysFalse,
            // zvec parity (ContainRewriteRule): `contain_all()` rewrites to `is not null`.
            FilterExpr::ContainAll { field, values } if values.is_empty() => FilterExpr::IsNotNull(field),
            other => other,
        }
    }

    let expr = rewrite_eq_or(expr);
    rewrite_contain_and_simplify(expr)
}

fn convert_function_expr(func: &sqlparser::ast::Function) -> ZResult<FilterExpr> {
    let name = func.name.to_string().to_ascii_lowercase();
    let args = extract_function_args(func)?;

    match name.as_str() {
        "contain_all" | "contain_any" => {
            if args.is_empty() {
                return Err(Status::invalid_argument(format!(
                    "{} requires at least the field argument",
                    name
                )));
            }
            let field = extract_field_name(args[0])?;
            let values = args[1..]
                .iter()
                .map(|e| convert_value(e))
                .collect::<ZResult<Vec<_>>>()?;

            if name == "contain_all" {
                Ok(FilterExpr::ContainAll { field, values })
            } else {
                Ok(FilterExpr::ContainAny { field, values })
            }
        }
        _ => Err(Status::invalid_argument(format!(
            "Function is not supported. {}",
            name
        ))),
    }
}

fn extract_function_args<'a>(func: &'a sqlparser::ast::Function) -> ZResult<Vec<&'a Expr>> {
    use sqlparser::ast::{FunctionArg, FunctionArgExpr, FunctionArguments};

    match &func.args {
        FunctionArguments::List(list) => {
            let mut out = Vec::with_capacity(list.args.len());
            for arg in &list.args {
                match arg {
                    FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => out.push(e),
                    _ => {
                        return Err(Status::invalid_argument(
                            "only positional expression arguments are supported in functions",
                        ));
                    }
                }
            }
            Ok(out)
        }
        _ => Err(Status::invalid_argument(
            "unsupported function argument shape in filter",
        )),
    }
}

fn convert_expr(expr: &Expr) -> ZResult<FilterExpr> {
    match expr {
        Expr::BinaryOp { left, op, right } => convert_binary_op(left, op, right),
        Expr::UnaryOp { op: UnaryOperator::Not, expr } => {
            // zvec parity: the SQL dialect used by zvec does not support a general
            // unary `NOT` operator; negation is only supported via:
            // - `NOT IN`
            // - `NOT CONTAIN_*`
            // - `IS NOT NULL`
            //
            // We still accept unary NOT here only for the internal rewrite of
            // `field NOT CONTAIN_* (...)` into `NOT contain_*(field, ...)`.
            let allowed = matches!(
                expr.as_ref(),
                Expr::Function(func)
                    if matches!(
                        func.name.to_string().to_ascii_lowercase().as_str(),
                        "contain_all" | "contain_any"
                    )
            );
            if !allowed {
                return Err(Status::invalid_argument(
                    "NOT is only supported for NOT IN / NOT CONTAIN_*",
                ));
            }
            Ok(FilterExpr::Not(Box::new(convert_expr(expr)?)))
        }
        Expr::IsNull(e) => {
            let field = extract_field_name(e)?;
            Ok(FilterExpr::IsNull(field))
        }
        Expr::IsNotNull(e) => {
            let field = extract_field_name(e)?;
            Ok(FilterExpr::IsNotNull(field))
        }
        Expr::Like { expr, pattern, negated, .. } => {
            if *negated {
                // zvec parity: upstream grammar does not support `NOT LIKE`.
                return Err(Status::invalid_argument("NOT LIKE is not supported"));
            }
            let field = extract_field_name(expr)?;
            let pat = match pattern.as_ref() {
                Expr::Value(SqlValue::SingleQuotedString(p))
                | Expr::Value(SqlValue::DoubleQuotedString(p)) => p.clone(),
                _ => {
                    return Err(Status::invalid_argument(
                        "LIKE pattern must be a string literal",
                    ));
                }
            };

            let like_expr = like_pattern_to_filter_expr(field, pat);
            Ok(like_expr)
        }
        Expr::InList { expr, list, negated } => {
            let field = extract_field_name(expr)?;
            const MAX_IN_LIST_LEN: usize = 20_000; // zvec parity: MAX_IN_LIST_LEN
            if list.len() > MAX_IN_LIST_LEN {
                return Err(Status::invalid_argument(format!(
                    "In rel expr only support list size no more than {}",
                    MAX_IN_LIST_LEN
                )));
            }
            let mut values = Vec::with_capacity(list.len());
            for v in list {
                values.push(convert_value(v)?);
            }
            Ok(FilterExpr::InList {
                field,
                values,
                negated: *negated,
            })
        }
        Expr::Function(func) => convert_function_expr(func),
        Expr::Nested(inner) => convert_expr(inner),
        _ => Err(Status::invalid_argument(format!("unsupported expression: {:?}", expr))),
    }
}

fn convert_binary_op(left: &Expr, op: &BinaryOperator, right: &Expr) -> ZResult<FilterExpr> {
    match op {
        BinaryOperator::And => {
            Ok(FilterExpr::And(
                Box::new(convert_expr(left)?),
                Box::new(convert_expr(right)?),
            ))
        }
        BinaryOperator::Or => {
            Ok(FilterExpr::Or(
                Box::new(convert_expr(left)?),
                Box::new(convert_expr(right)?),
            ))
        }
        BinaryOperator::Eq => compare_expr(left, right, CompareOp::Equal),
        BinaryOperator::NotEq => compare_expr(left, right, CompareOp::NotEqual),
        BinaryOperator::Lt => compare_expr(left, right, CompareOp::LessThan),
        BinaryOperator::LtEq => compare_expr(left, right, CompareOp::LessEqual),
        BinaryOperator::Gt => compare_expr(left, right, CompareOp::GreaterThan),
        BinaryOperator::GtEq => compare_expr(left, right, CompareOp::GreaterEqual),
        _ => Err(Status::invalid_argument(format!("unsupported operator: {:?}", op))),
    }
}

fn extract_array_length_field(expr: &Expr) -> Option<String> {
    use sqlparser::ast::{FunctionArg, FunctionArgExpr, FunctionArguments};

    let Expr::Function(func) = expr else { return None; };
    if func.name.to_string().to_ascii_lowercase() != "array_length" {
        return None;
    }

    let args = match &func.args {
        FunctionArguments::List(list) => &list.args,
        _ => return None,
    };
    if args.len() != 1 {
        return None;
    }
    let FunctionArg::Unnamed(FunctionArgExpr::Expr(inner)) = &args[0] else { return None; };
    extract_field_name(inner).ok()
}

fn parse_u32_len(value: &Value) -> Option<u32> {
    match value {
        Value::I64(v) => u32::try_from(*v).ok(),
        Value::U64(v) => u32::try_from(*v).ok(),
        Value::I32(v) => u32::try_from(*v).ok(),
        Value::U32(v) => Some(*v),
        Value::F64(v) => {
            if v.is_finite() && v.fract() == 0.0 && *v >= 0.0 && *v <= (u32::MAX as f64) {
                Some(*v as u32)
            } else {
                None
            }
        }
        Value::F32(v) => {
            if v.is_finite() && v.fract() == 0.0 && *v >= 0.0 && *v <= (u32::MAX as f32) {
                Some(*v as u32)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn compare_expr(left: &Expr, right: &Expr, op: CompareOp) -> ZResult<FilterExpr> {
    // array_length(field) op <int>
    if let Some(field) = extract_array_length_field(left) {
        let v = convert_value(right)?;
        let Some(len) = parse_u32_len(&v) else {
            return Err(Status::invalid_argument("array_length compare requires an integer literal"));
        };
        return Ok(FilterExpr::ArrayLengthCompare { field, op, len });
    }
    if let Some(field) = extract_array_length_field(right) {
        let v = convert_value(left)?;
        let Some(len) = parse_u32_len(&v) else {
            return Err(Status::invalid_argument("array_length compare requires an integer literal"));
        };
        return Ok(FilterExpr::ArrayLengthCompare {
            field,
            op: reverse_compare_op(op),
            len,
        });
    }

    // Handle both "field op value" and "value op field"
    let (field, value) = if let Expr::Identifier(id) = left {
        (id.value.clone(), convert_value(right)?)
    } else if let Expr::Identifier(id) = right {
        return Ok(FilterExpr::Compare {
            field: id.value.clone(),
            op: reverse_compare_op(op),
            value: convert_value(left)?,
        });
    } else {
        return Err(Status::invalid_argument("comparison must involve a field name"));
    };

    Ok(FilterExpr::Compare { field, op, value })
}

fn reverse_compare_op(op: CompareOp) -> CompareOp {
    match op {
        CompareOp::Equal => CompareOp::Equal,
        CompareOp::NotEqual => CompareOp::NotEqual,
        CompareOp::LessThan => CompareOp::GreaterThan,
        CompareOp::LessEqual => CompareOp::GreaterEqual,
        CompareOp::GreaterThan => CompareOp::LessThan,
        CompareOp::GreaterEqual => CompareOp::LessEqual,
    }
}

fn extract_field_name(expr: &Expr) -> ZResult<String> {
    match expr {
        Expr::Identifier(id) => {
            // zvec dialect: identifiers cannot contain '.' (dot) characters.
            // Dots must not be permitted even if sqlparser treats them as a single
            // identifier (e.g. backtick-quoted) because zvec has no identifier-quoting.
            if id.value.contains('.') {
                return Err(Status::invalid_argument("compound identifiers are not supported"));
            }
            Ok(id.value.clone())
        }
        _ => Err(Status::invalid_argument("expected field identifier")),
    }
}

fn convert_value(expr: &Expr) -> ZResult<Value> {
    match expr {
        Expr::Value(v) => match v {
            SqlValue::Number(n, _) => {
                if n.contains('.') {
                    n.parse::<f64>().map(Value::F64)
                        .map_err(|_| Status::invalid_argument(format!("invalid number: {}", n)))
                } else {
                    n.parse::<i64>().map(Value::I64)
                        .or_else(|_| n.parse::<u64>().map(Value::U64))
                        .map_err(|_| Status::invalid_argument(format!("invalid integer: {}", n)))
                }
            }
            SqlValue::SingleQuotedString(s) | SqlValue::DoubleQuotedString(s) => {
                // zvec parity: treat \" and \' inside SQL strings as escaped quotes.
                let s = s.replace("\\\"", "\"").replace("\\'", "'");
                Ok(Value::String(s))
            }
            SqlValue::Boolean(b) => Ok(Value::Bool(*b)),
            SqlValue::Null => Ok(Value::Null),
            _ => Err(Status::invalid_argument(format!("unsupported value type: {:?}", v))),
        },
        Expr::UnaryOp { op: UnaryOperator::Minus, expr } => {
            match convert_value(expr)? {
                Value::I64(v) => Ok(Value::I64(-v)),
                Value::F64(v) => Ok(Value::F64(-v)),
                _ => Err(Status::invalid_argument("negation only valid for numeric literals")),
            }
        }
        _ => Err(Status::invalid_argument(format!("expected literal value, got: {:?}", expr))),
    }
}

fn like_pattern_to_filter_expr(field: String, pattern: String) -> FilterExpr {
    // zvec parity: treat `\` as an escape inside LIKE patterns (notably for `\%` / `\_`).
    fn scan_unescaped_wildcards(pat: &str) -> (Vec<usize>, Vec<usize>) {
        let bytes = pat.as_bytes();
        let mut percents: Vec<usize> = Vec::new();
        let mut underscores: Vec<usize> = Vec::new();
        let mut i = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'\\' => {
                    i = (i + 2).min(bytes.len());
                }
                b'%' => {
                    percents.push(i);
                    i += 1;
                }
                b'_' => {
                    underscores.push(i);
                    i += 1;
                }
                _ => i += 1,
            }
        }
        (percents, underscores)
    }

    fn unescape_like_literal(pat: &str) -> String {
        let bytes = pat.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'\\' {
                if i + 1 < bytes.len() {
                    out.push(bytes[i + 1]);
                    i += 2;
                } else {
                    // Trailing '\' — keep it literally.
                    out.push(b'\\');
                    i += 1;
                }
            } else {
                out.push(bytes[i]);
                i += 1;
            }
        }
        String::from_utf8_lossy(&out).to_string()
    }

    let (percents, underscores) = scan_unescaped_wildcards(&pattern);

    // No unescaped wildcards => exact match.
    if percents.is_empty() && underscores.is_empty() {
        return FilterExpr::Compare {
            field,
            op: CompareOp::Equal,
            value: Value::String(unescape_like_literal(&pattern)),
        };
    }

    // Single unescaped '%' and no '_' => prefix/suffix optimization.
    if underscores.is_empty() && percents.len() == 1 {
        let loc = percents[0];
        if loc == pattern.len().saturating_sub(1) {
            let prefix = unescape_like_literal(&pattern[..loc]);
            return FilterExpr::HasPrefix { field, prefix };
        }
        if loc == 0 {
            let suffix = unescape_like_literal(&pattern[1..]);
            return FilterExpr::HasSuffix { field, suffix };
        }
    }

    FilterExpr::LikePattern { field, pattern }
}

pub fn validate_filter_expr(filter: &FilterExpr, schema: &CollectionSchema) -> ZResult<()> {
    const MAX_ARRAY_FIELD_LEN: usize = 32; // zvec parity: MAX_ARRAY_FIELD_LEN
    const MAX_IN_LIST_LEN: usize = 20_000; // zvec parity: MAX_IN_LIST_LEN
    match filter {
        FilterExpr::AlwaysTrue | FilterExpr::AlwaysFalse => Ok(()),
        FilterExpr::And(a, b) | FilterExpr::Or(a, b) => {
            validate_filter_expr(a, schema)?;
            validate_filter_expr(b, schema)
        }
        FilterExpr::Not(inner) => validate_filter_expr(inner, schema),
        FilterExpr::IsNull(field) | FilterExpr::IsNotNull(field) => {
            require_field(schema, field).map(|_| ())
        }
        FilterExpr::ArrayLengthCompare { field, .. } => {
            let fs = require_field(schema, field)?;
            if !matches!(
                fs.data_type,
                DataType::ArrayBinary
                    | DataType::ArrayBool
                    | DataType::ArrayInt32
                    | DataType::ArrayInt64
                    | DataType::ArrayUint32
                    | DataType::ArrayUint64
                    | DataType::ArrayFp32
                    | DataType::ArrayFp64
                    | DataType::ArrayString
            ) {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: array_length requires an array field, got '{}' ({:?})",
                    field, fs.data_type
                )));
            }
            Ok(())
        }
        FilterExpr::HasPrefix { field, .. }
        | FilterExpr::HasSuffix { field, .. }
        | FilterExpr::LikePattern { field, .. } => {
            let fs = require_field(schema, field)?;
            if fs.data_type != DataType::String {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: LIKE requires string field, got '{}' ({:?})",
                    field, fs.data_type
                )));
            }
            Ok(())
        }
        FilterExpr::ContainAll { field, values } | FilterExpr::ContainAny { field, values } => {
            let fs = require_field(schema, field)?;
            if !matches!(
                fs.data_type,
                DataType::ArrayBinary
                    | DataType::ArrayBool
                    | DataType::ArrayInt32
                    | DataType::ArrayInt64
                    | DataType::ArrayUint32
                    | DataType::ArrayUint64
                    | DataType::ArrayFp32
                    | DataType::ArrayFp64
                    | DataType::ArrayString
            ) {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: contain requires an array field, got '{}' ({:?})",
                    field, fs.data_type
                )));
            }
            if values.len() > MAX_ARRAY_FIELD_LEN {
                return Err(Status::invalid_argument(format!(
                    "Contain_* rel expr only support list size no more than {}",
                    MAX_ARRAY_FIELD_LEN
                )));
            }
            if values
                .iter()
                .any(|v| !is_value_compatible_for_field(fs.data_type, v))
            {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: contain values are incompatible with field '{}'",
                    field
                )));
            }
            Ok(())
        }
        FilterExpr::Compare { field, op, value } => {
            let fs = require_field(schema, field)?;
            if matches!(
                fs.data_type,
                DataType::ArrayBinary
                    | DataType::ArrayBool
                    | DataType::ArrayInt32
                    | DataType::ArrayInt64
                    | DataType::ArrayUint32
                    | DataType::ArrayUint64
                    | DataType::ArrayFp32
                    | DataType::ArrayFp64
                    | DataType::ArrayString
            ) {
                return Err(Status::invalid_argument(
                    "Contain_* rel expr only works with array data type and array data type only works with contain_* op.",
                ));
            }
            if !is_value_compatible_for_field(fs.data_type, value) {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: type mismatch for field '{}'",
                    field
                )));
            }
            if fs.data_type == DataType::Bool
                && !matches!(op, CompareOp::Equal | CompareOp::NotEqual)
            {
                return Err(Status::invalid_argument(
                    "invalid filter: bool fields only support '=' and '!='",
                ));
            }
            Ok(())
        }
        FilterExpr::InList { field, values, .. } => {
            let fs = require_field(schema, field)?;
            if matches!(
                fs.data_type,
                DataType::ArrayBinary
                    | DataType::ArrayBool
                    | DataType::ArrayInt32
                    | DataType::ArrayInt64
                    | DataType::ArrayUint32
                    | DataType::ArrayUint64
                    | DataType::ArrayFp32
                    | DataType::ArrayFp64
                    | DataType::ArrayString
            ) {
                return Err(Status::invalid_argument(
                    "Contain_* rel expr only works with array data type and array data type only works with contain_* op.",
                ));
            }
            if values.is_empty() {
                return Err(Status::invalid_argument("invalid filter: IN list cannot be empty"));
            }
            if values.len() > MAX_IN_LIST_LEN {
                return Err(Status::invalid_argument(format!(
                    "In rel expr only support list size no more than {}",
                    MAX_IN_LIST_LEN
                )));
            }
            if values
                .iter()
                .any(|v| !is_value_compatible_for_field(fs.data_type, v))
            {
                return Err(Status::invalid_argument(format!(
                    "invalid filter: type mismatch for field '{}'",
                    field
                )));
            }
            if fs.data_type == DataType::Bool {
                return Err(Status::invalid_argument(
                    "invalid filter: bool fields do not support IN lists",
                ));
            }
            Ok(())
        }
    }
}

fn require_field<'a>(schema: &'a CollectionSchema, field: &str) -> ZResult<&'a finch_types::FieldSchema> {
    schema.get_field(field).ok_or_else(|| {
        Status::invalid_argument(format!("invalid filter: unknown field '{}'", field))
    })
}

fn array_element_type(dt: DataType) -> Option<DataType> {
    use DataType as D;
    match dt {
        D::ArrayBinary => Some(D::Bytes),
        D::ArrayString => Some(D::String),
        D::ArrayBool => Some(D::Bool),
        D::ArrayInt32 => Some(D::Int32),
        D::ArrayInt64 => Some(D::Int64),
        D::ArrayUint32 => Some(D::Uint32),
        D::ArrayUint64 => Some(D::Uint64),
        D::ArrayFp32 => Some(D::Float32),
        D::ArrayFp64 => Some(D::Float64),
        _ => None,
    }
}

fn is_value_compatible_for_field(dtype: DataType, value: &Value) -> bool {
    // zvec parity: NULL constants are only valid via `IS NULL` / `IS NOT NULL`.
    if matches!(value, Value::Null) {
        return false;
    }

    // For contain_* on array fields, validate against the element type.
    if let Some(el) = array_element_type(dtype) {
        return is_value_compatible_for_field(el, value);
    }

    use DataType as D;
    match dtype {
        D::String => matches!(value, Value::String(_)),
        D::Bool => matches!(value, Value::Bool(_)),
        D::Bytes | D::Binary => matches!(value, Value::Bytes(_)),

        // zvec parity: integer fields only accept integer literals (not floats).
        D::Int8 => match value {
            Value::I64(v) => *v >= i8::MIN as i64 && *v <= i8::MAX as i64,
            Value::I32(v) => *v >= i8::MIN as i32 && *v <= i8::MAX as i32,
            Value::I16(v) => *v >= i8::MIN as i16 && *v <= i8::MAX as i16,
            Value::I8(_) => true,
            _ => false,
        },
        D::Int16 => match value {
            Value::I64(v) => *v >= i16::MIN as i64 && *v <= i16::MAX as i64,
            Value::I32(v) => *v >= i16::MIN as i32 && *v <= i16::MAX as i32,
            Value::I16(_) => true,
            Value::I8(_) => true,
            _ => false,
        },
        D::Int32 => match value {
            Value::I64(v) => *v >= i32::MIN as i64 && *v <= i32::MAX as i64,
            Value::I32(_) => true,
            Value::I16(_) => true,
            Value::I8(_) => true,
            _ => false,
        },
        D::Int64 => matches!(value, Value::I64(_) | Value::I32(_) | Value::I16(_) | Value::I8(_)),

        D::Uint8 => match value {
            Value::I64(v) => *v >= 0 && *v <= u8::MAX as i64,
            Value::I32(v) => *v >= 0 && (*v as i64) <= u8::MAX as i64,
            Value::U64(v) => *v <= u8::MAX as u64,
            Value::U32(v) => *v <= u8::MAX as u32,
            Value::U16(v) => *v <= u8::MAX as u16,
            Value::U8(_) => true,
            _ => false,
        },
        D::Uint16 => match value {
            Value::I64(v) => *v >= 0 && *v <= u16::MAX as i64,
            Value::I32(v) => *v >= 0 && (*v as i64) <= u16::MAX as i64,
            Value::U64(v) => *v <= u16::MAX as u64,
            Value::U32(v) => *v <= u16::MAX as u32,
            Value::U16(_) => true,
            Value::U8(_) => true,
            _ => false,
        },
        D::Uint32 => match value {
            Value::I64(v) => *v >= 0 && *v <= u32::MAX as i64,
            Value::I32(v) => *v >= 0,
            Value::U64(v) => *v <= u32::MAX as u64,
            Value::U32(_) => true,
            Value::U16(_) => true,
            Value::U8(_) => true,
            _ => false,
        },
        D::Uint64 => match value {
            Value::I64(v) => *v >= 0,
            Value::I32(v) => *v >= 0,
            Value::U64(_) => true,
            Value::U32(_) => true,
            Value::U16(_) => true,
            Value::U8(_) => true,
            _ => false,
        },

        // zvec parity: float fields accept INT or FLOAT literals.
        D::Float16 | D::Float32 => match value {
            Value::I64(_) | Value::I32(_) | Value::I16(_) | Value::I8(_) => true,
            Value::F64(v) => v.is_finite() && *v >= f32::MIN as f64 && *v <= f32::MAX as f64,
            Value::F32(v) => v.is_finite(),
            Value::F16(v) => v.to_f32().is_finite(),
            _ => false,
        },
        D::Float64 => match value {
            Value::I64(_) | Value::I32(_) | Value::I16(_) | Value::I8(_) => true,
            Value::F64(v) => v.is_finite(),
            Value::F32(v) => v.is_finite(),
            Value::F16(v) => v.to_f32().is_finite(),
            _ => false,
        },

        _ => false,
    }
}

pub fn count_filter_terms(expr: &FilterExpr) -> usize {
    match expr {
        FilterExpr::AlwaysTrue | FilterExpr::AlwaysFalse => 0,
        FilterExpr::And(a, b) | FilterExpr::Or(a, b) => count_filter_terms(a) + count_filter_terms(b),
        FilterExpr::Not(inner) => count_filter_terms(inner),
        FilterExpr::Compare { .. }
        | FilterExpr::IsNull(_)
        | FilterExpr::IsNotNull(_)
        | FilterExpr::InList { .. }
        | FilterExpr::ContainAll { .. }
        | FilterExpr::ContainAny { .. }
        | FilterExpr::LikePattern { .. }
        | FilterExpr::HasPrefix { .. }
        | FilterExpr::HasSuffix { .. }
        | FilterExpr::ArrayLengthCompare { .. } => 1,
    }
}

pub fn enforce_max_filter_terms(expr: &FilterExpr) -> ZResult<()> {
    // zvec parity: kMaxNumOfFilters = 4096 (SearchCondCheckWalker in query_analyzer.cc).
    const MAX_NUM_FILTERS: usize = 4096;
    let n = count_filter_terms(expr);
    if n > MAX_NUM_FILTERS {
        return Err(Status::invalid_argument(format!(
            "max number of filters is limited to {}",
            MAX_NUM_FILTERS
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use finch_types::{FieldSchema, StatusCode};

    #[test]
    fn test_parse_simple() {
        let expr = parse_filter("age > 30").unwrap();
        if let FilterExpr::Compare { field, op, value } = &expr {
            assert_eq!(field, "age");
            assert_eq!(*op, CompareOp::GreaterThan);
            assert_eq!(*value, Value::I64(30));
        } else {
            panic!("expected Compare");
        }
    }

    #[test]
    fn test_parse_and() {
        let expr = parse_filter("age > 30 AND name = 'alice'").unwrap();
        assert!(matches!(expr, FilterExpr::And(_, _)));
    }

    #[test]
    fn test_parse_empty() {
        let expr = parse_filter("").unwrap();
        assert!(matches!(expr, FilterExpr::AlwaysTrue));
    }

    #[test]
    fn test_parse_in_list() {
        let expr = parse_filter("age IN (10, 20)").unwrap();
        assert!(matches!(expr, FilterExpr::InList { .. }));
    }

    #[test]
    fn test_parse_not_in_list() {
        let expr = parse_filter("age NOT IN (10, 20)").unwrap();
        if let FilterExpr::InList { negated, .. } = expr {
            assert!(negated);
        } else {
            panic!("expected InList");
        }
    }

    #[test]
    fn test_general_unary_not_is_rejected_like_zvec_dialect() {
        let err = parse_filter("NOT (age = 10)").unwrap_err();
        assert!(err.to_string().contains("NOT is only supported"));
    }

    #[test]
    fn test_keyword_identifiers_parse_in_identifier_positions_like_zvec() {
        // zvec dialect allows keywords to be used as identifiers; ensure we
        // normalize them so sqlparser accepts them.
        let expr = parse_filter("or = 1").unwrap();
        assert!(matches!(expr, FilterExpr::Compare { field, op: CompareOp::Equal, .. } if field == "or"));

        let expr = parse_filter("select != 2").unwrap();
        assert!(matches!(expr, FilterExpr::Compare { field, op: CompareOp::NotEqual, .. } if field == "select"));

        // Keyword ident inside a function call (via CONTAIN rewrite).
        let expr = parse_filter("or contain_any ('a')").unwrap();
        assert!(matches!(expr, FilterExpr::ContainAny { field, values } if field == "or" && values.len() == 1));

        // Keyword ident inside array_length(...) function.
        let expr = parse_filter("array_length(and) >= 1").unwrap();
        assert!(matches!(expr, FilterExpr::ArrayLengthCompare { field, op: CompareOp::GreaterEqual, len: 1 } if field == "and"));
    }

    #[test]
    fn test_enforce_max_filter_terms_matches_zvec_limit() {
        // Build a balanced AND tree with 4097 leaf predicates, which should be rejected.
        fn leaf(i: i64) -> FilterExpr {
            FilterExpr::Compare {
                field: "age".to_string(),
                op: CompareOp::Equal,
                value: Value::I64(i),
            }
        }

        let mut nodes: Vec<FilterExpr> = (0..4097).map(leaf).collect();
        while nodes.len() > 1 {
            let mut next: Vec<FilterExpr> = Vec::with_capacity((nodes.len() + 1) / 2);
            for chunk in nodes.chunks(2) {
                if chunk.len() == 2 {
                    next.push(FilterExpr::And(Box::new(chunk[0].clone()), Box::new(chunk[1].clone())));
                } else {
                    next.push(chunk[0].clone());
                }
            }
            nodes = next;
        }

        let expr = nodes.pop().unwrap();
        let err = enforce_max_filter_terms(&expr).unwrap_err();
        assert!(err.to_string().contains("max number of filters is limited to 4096"));
    }

    #[test]
    fn test_parse_double_quoted_string_literals_are_accepted() {
        // zvec accepts "..." as string literals; normalize_zvec_string_escapes rewrites them so
        // sqlparser can parse under GenericDialect.
        let expr = parse_filter(r#"name IN ("user_1", "user_2")"#).unwrap();
        match expr {
            FilterExpr::InList { field, values, negated } => {
                assert_eq!(field, "name");
                assert!(!negated);
                assert_eq!(values.len(), 2);
                assert!(matches!(&values[0], Value::String(s) if s == "user_1"));
                assert!(matches!(&values[1], Value::String(s) if s == "user_2"));
            }
            other => panic!("expected InList, got {:?}", other),
        }

        let expr = parse_filter(r#"category NOT IN ("a", "b", "c")"#).unwrap();
        match expr {
            FilterExpr::InList { field, values, negated } => {
                assert_eq!(field, "category");
                assert!(negated);
                assert_eq!(values.len(), 3);
            }
            other => panic!("expected InList, got {:?}", other),
        }
    }

    #[test]
    fn test_parse_contain_any_infix() {
        let expr = parse_filter("tags contain_any ('a', 'b')").unwrap();
        assert!(matches!(expr, FilterExpr::ContainAny { .. }));
    }

    #[test]
    fn test_parse_contain_empty_list_infix_is_accepted() {
        let expr = parse_filter("tags contain_any ()").unwrap();
        assert!(matches!(expr, FilterExpr::ContainAny { .. }));
        let expr = parse_filter("tags contain_all ()").unwrap();
        assert!(matches!(expr, FilterExpr::ContainAll { .. }));
    }

    #[test]
    fn test_rewrite_contain_empty_list_matches_zvec_semantics() {
        let expr = rewrite_for_zvec_parity(parse_filter("tags contain_any ()").unwrap());
        assert!(matches!(expr, FilterExpr::AlwaysFalse));

        let expr = rewrite_for_zvec_parity(parse_filter("tags contain_all ()").unwrap());
        assert!(matches!(expr, FilterExpr::IsNotNull(field) if field == "tags"));

        let expr = rewrite_for_zvec_parity(parse_filter("tags NOT CONTAIN_ANY ()").unwrap());
        assert!(matches!(expr, FilterExpr::IsNotNull(field) if field == "tags"));

        let expr = rewrite_for_zvec_parity(parse_filter("tags NOT CONTAIN_ALL ()").unwrap());
        assert!(matches!(expr, FilterExpr::AlwaysFalse));
    }

    #[test]
    fn test_rewrite_eq_or_becomes_in_list() {
        let expr = rewrite_for_zvec_parity(parse_filter("age = 10 OR age = 20").unwrap());
        assert!(matches!(
            expr,
            FilterExpr::InList { field, values, negated: false }
            if field == "age" && values.len() == 2
        ));
    }

    #[test]
    fn test_rewrite_ne_or_becomes_not_in_list() {
        let expr = rewrite_for_zvec_parity(parse_filter("age != 10 OR age != 20").unwrap());
        assert!(matches!(
            expr,
            FilterExpr::InList { field, values, negated: true }
            if field == "age" && values.len() == 2
        ));
    }

    #[test]
    fn test_rewrite_eq_and_ne_or_becomes_or_of_lists() {
        let expr = rewrite_for_zvec_parity(parse_filter("age != 10 OR age != 20 OR age = 30 OR age = 40").unwrap());
        // Order matters (zvec-style): NOT IN list first, then IN list.
        assert!(matches!(
            expr,
            FilterExpr::Or(a, b)
            if matches!(&*a, FilterExpr::InList { field, negated: true, values } if field == "age" && values.len() == 2)
                && matches!(&*b, FilterExpr::InList { field, negated: false, values } if field == "age" && values.len() == 2)
        ));
    }

    #[test]
    fn test_rewrite_does_not_merge_preexisting_in() {
        let expr = rewrite_for_zvec_parity(parse_filter("age IN (10, 20) OR age = 30").unwrap());
        assert!(matches!(expr, FilterExpr::Or(_, _)));
    }

    #[test]
    fn test_rewrite_mixed_or_and_matches_zvec_examples() {
        // zvec simple_rewriter_test: "gender =1 and age = 10 or age = 20 or age = 30 or age = 40"
        let expr = rewrite_for_zvec_parity(parse_filter("gender = 1 AND age = 10 OR age = 20 OR age = 30 OR age = 40").unwrap());
        assert!(matches!(
            expr,
            FilterExpr::Or(a, b)
            if matches!(&*a, FilterExpr::And(_, _))
                && matches!(&*b, FilterExpr::InList { field, negated: false, values } if field == "age" && values.len() == 3)
        ));

        // zvec simple_rewriter_test: "age = 10 or age = 20 or age = 30 or age = 40 and gender = 1"
        let expr = rewrite_for_zvec_parity(parse_filter("age = 10 OR age = 20 OR age = 30 OR age = 40 AND gender = 1").unwrap());
        assert!(matches!(
            expr,
            FilterExpr::Or(a, b)
            if matches!(&*a, FilterExpr::InList { field, negated: false, values } if field == "age" && values.len() == 3)
                && matches!(&*b, FilterExpr::And(_, _))
        ));
    }

    #[test]
    fn test_parse_string_backslash_quote_escape_matches_zvec() {
        let expr = parse_filter("name = 'it\\'s'").unwrap();
        assert!(matches!(
            expr,
            FilterExpr::Compare { field, op: CompareOp::Equal, value: Value::String(s) }
            if field == "name" && s == "it's"
        ));

        let expr = parse_filter("name = 'a\\\"b'").unwrap();
        assert!(matches!(
            expr,
            FilterExpr::Compare { field, op: CompareOp::Equal, value: Value::String(s) }
            if field == "name" && s == "a\"b"
        ));
    }

    #[test]
    fn test_like_pattern_escaped_wildcards_can_be_exact_or_prefix() {
        // Escaped '%' is literal => no wildcard => equality.
        let expr = parse_filter("name LIKE 'abc\\%'").unwrap();
        assert!(matches!(
            expr,
            FilterExpr::Compare { field, op: CompareOp::Equal, value: Value::String(s) }
            if field == "name" && s == "abc%"
        ));

        // Unescaped trailing '%' => prefix optimization.
        let expr = parse_filter("name LIKE 'abc%'").unwrap();
        assert!(matches!(
            expr,
            FilterExpr::HasPrefix { field, prefix }
            if field == "name" && prefix == "abc"
        ));
    }

    #[test]
    fn test_parse_like_pattern() {
        let expr = parse_filter("name LIKE '%ali_%'").unwrap();
        assert!(matches!(expr, FilterExpr::LikePattern { .. }));
    }

    #[test]
    fn test_parse_like_exact_becomes_eq() {
        let expr = parse_filter("name LIKE 'alice'").unwrap();
        assert!(matches!(
            expr,
            FilterExpr::Compare {
                op: CompareOp::Equal,
                value: Value::String(_),
                ..
            }
        ));
    }

    #[test]
    fn test_parse_like_prefix_becomes_has_prefix() {
        let expr = parse_filter("name LIKE 'ali%'").unwrap();
        assert!(matches!(expr, FilterExpr::HasPrefix { .. }));
    }

    #[test]
    fn test_parse_like_suffix_becomes_has_suffix() {
        let expr = parse_filter("name LIKE '%ice'").unwrap();
        assert!(matches!(expr, FilterExpr::HasSuffix { .. }));
    }

    #[test]
    fn test_parse_has_prefix_function() {
        let err = parse_filter("has_prefix(name, 'ali')").unwrap_err();
        assert_eq!(err.code, StatusCode::InvalidArgument);
    }

    #[test]
    fn test_parse_has_suffix_function() {
        let err = parse_filter("has_suffix(name, 'ice')").unwrap_err();
        assert_eq!(err.code, StatusCode::InvalidArgument);
    }

    #[test]
    fn test_parse_array_length_compare() {
        let expr = parse_filter("array_length(tags) >= 2").unwrap();
        assert!(matches!(expr, FilterExpr::ArrayLengthCompare { .. }));
    }

    #[test]
    fn test_parse_loose_identifier_with_leading_digit_and_dash_is_accepted() {
        let expr = parse_filter("1-dash_score_field = 'test'").unwrap();
        assert!(matches!(
            expr,
            FilterExpr::Compare { field, op: CompareOp::Equal, value: Value::String(s) }
            if field == "1-dash_score_field" && s == "test"
        ));
    }

    #[test]
    fn test_parse_is_null_rejects_compound_identifier() {
        let err = parse_filter("a.b is null").unwrap_err();
        assert_eq!(err.code, StatusCode::InvalidArgument);
    }

    #[test]
    fn test_parse_is_not_null_rejects_compound_identifier() {
        let err = parse_filter("a.b is not null").unwrap_err();
        assert_eq!(err.code, StatusCode::InvalidArgument);
    }

    #[test]
    fn test_parse_backtick_quoted_dot_identifier_is_rejected_like_zvec() {
        let err = parse_filter("`a.b` is null").unwrap_err();
        assert_eq!(err.code, StatusCode::InvalidArgument);
    }

    #[test]
    fn test_parse_angle_bracket_not_equal_is_rejected_like_zvec() {
        let err = parse_filter("age <> 1").unwrap_err();
        assert_eq!(err.code, StatusCode::InvalidArgument);
    }

    #[test]
    fn test_parse_double_equals_is_rejected_like_zvec() {
        let err = parse_filter("age == 1").unwrap_err();
        assert_eq!(err.code, StatusCode::InvalidArgument);
    }

    #[test]
    fn test_parse_contain_any_function_call_is_rejected_like_zvec() {
        let err = parse_filter("contain_any(tags, 'x')").unwrap_err();
        assert_eq!(err.code, StatusCode::InvalidArgument);
    }

    #[test]
    fn test_in_list_size_limit_matches_zvec() {
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("age", DataType::Int32))
            .with_field(FieldSchema::new("name", DataType::String));

        let values = (0..=20_000).map(|v| Value::I64(v)).collect::<Vec<_>>();
        let expr = FilterExpr::InList {
            field: "age".to_string(),
            values,
            negated: false,
        };

        let err = validate_filter_expr(&expr, &schema).unwrap_err();
        assert!(err.message.contains("In rel expr only support list size no more than 20000"));
    }
}
