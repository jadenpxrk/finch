use super::*;

pub(super) fn reject_unsupported_syntax(sql: &str) -> ZResult<()> {
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Mode {
        Normal,
        Single,
        Double,
        LineComment,
        BlockComment,
    }

    let chars: Vec<char> = sql.chars().collect();
    let mut mode = Mode::Normal;
    let mut square_depth: usize = 0;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        match mode {
            Mode::Normal => match c {
                '-' => {
                    // `--` starts a single-line comment and must be ignored.
                    if i + 1 < chars.len() && chars[i + 1] == '-' {
                        mode = Mode::LineComment;
                        i += 2;
                        continue;
                    }
                    // '-' is only valid inside identifiers (REGULAR_ID includes '-')
                    // or as part of a numeric token (`-1`, `-1.2`, `-1e-3`). The parser grammar does
                    // not accept a standalone MINUS_SIGN token, so `- 1` / `-(1)` are syntax errors.
                    if square_depth == 0 {
                        if i + 1 < chars.len()
                            && (chars[i + 1].is_ascii_whitespace() || chars[i + 1] == '(')
                        {
                            return Err(Status::invalid_argument("syntax error"));
                        }
                    }
                }
                '/' => {
                    // `/* ... */` is a multi-line comment and must be ignored.
                    if i + 1 < chars.len() && chars[i + 1] == '*' {
                        mode = Mode::BlockComment;
                        i += 2;
                        continue;
                    }
                }
                '[' => {
                    square_depth += 1;
                }
                ']' => {
                    if square_depth > 0 {
                        square_depth -= 1;
                    }
                }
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
                    return Err(Status::invalid_argument("syntax error"));
                }
                '+' => {
                    // `+` is not an operator in filters; the only valid
                    // use is as part of an exponent token (e.g. `1e+3`).
                    let is_exponent_plus = i >= 2
                        && matches!(chars[i - 1], 'e' | 'E')
                        && chars[i - 2].is_ascii_digit();
                    if !is_exponent_plus {
                        return Err(Status::invalid_argument("syntax error"));
                    }
                }
                '=' => {
                    if i + 1 < chars.len() && chars[i + 1] == '=' {
                        return Err(Status::invalid_argument("syntax error"));
                    }
                }
                '<' => {
                    if i + 1 < chars.len() && chars[i + 1] == '>' {
                        return Err(Status::invalid_argument("syntax error"));
                    }
                }
                _ => {
                    // CONTAIN_* is an infix operator, not a function call.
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
                        if word == "in" {
                            // `IN ()` is a syntax error.
                            // (in_value_expr_list is non-empty; sqlparser may accept empty lists.)
                            let mut k = end;
                            while k < chars.len() && chars[k].is_ascii_whitespace() {
                                k += 1;
                            }
                            if k < chars.len() && chars[k] == '(' {
                                k += 1;
                                while k < chars.len() && chars[k].is_ascii_whitespace() {
                                    k += 1;
                                }
                                if k < chars.len() && chars[k] == ')' {
                                    return Err(Status::invalid_argument("syntax error"));
                                }
                            }
                        }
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
                                    // Infix operator form supported; Finch rewrites it later.
                                    i = end;
                                    continue;
                                }
                                return Err(Status::invalid_argument("syntax error"));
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
                    // string literals only support backslash escapes
                    // (SQUOTA_STRING does not accept SQL-standard `''`).
                    if i + 1 < chars.len() && chars[i + 1] == '\'' {
                        return Err(Status::invalid_argument("syntax error"));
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
                    // string literals only support backslash escapes
                    // (DQUOTA_STRING does not accept SQL-standard `""`).
                    if i + 1 < chars.len() && chars[i + 1] == '"' {
                        return Err(Status::invalid_argument("syntax error"));
                    }
                    mode = Mode::Normal;
                }
            }
            Mode::LineComment => {
                if c == '\n' || c == '\r' {
                    mode = Mode::Normal;
                }
            }
            Mode::BlockComment => {
                if c == '*' && i + 1 < chars.len() && chars[i + 1] == '/' {
                    mode = Mode::Normal;
                    i += 2;
                    continue;
                }
            }
        }
        i += 1;
    }

    // unterminated tokens are lexer errors. Surface them
    // as a stable `syntax error` rather than depending on sqlparser behavior.
    match mode {
        Mode::Normal | Mode::LineComment => Ok(()),
        Mode::Single | Mode::Double | Mode::BlockComment => {
            Err(Status::invalid_argument("syntax error"))
        }
    }
}

pub(super) fn rewrite_contain_ops(input: &str) -> String {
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

/// allow "loose" field identifiers in filters (not strict SQL identifiers),
/// notably leading digits and `-` (dash) characters.
///
/// sqlparser parses these as arithmetic unless quoted, so we normalize them to
/// backtick-quoted identifiers (MySQL-style) outside of string literals.
pub(super) fn normalize_reference_identifier_quoting(sql: &str) -> String {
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

    fn scan_reference_numeric_token(chars: &[char], start: usize) -> Option<usize> {
        // tokenizer (SQLLexer.g4):
        // - INTEGER: MINUS_SIGN? UNSIGNED_INTEGER
        // - FLOAT:   MINUS_SIGN? FLOAT_FRAGMENT ('E' ('+'|'-')? (FLOAT_FRAGMENT | UNSIGNED_INTEGER_FRAGMENT))? ('D' | 'F')?
        //
        // Important: REGULAR_ID also matches digits/letters/'_'/'-' and wins on *longer match*.
        // Only treat `start..end` as numeric if the token is not
        // immediately followed by a REGULAR_ID character.

        fn is_regular_id_char(c: char) -> bool {
            c.is_ascii_alphanumeric() || matches!(c, '_' | '-')
        }

        let mut i = start;
        if i >= chars.len() {
            return None;
        }

        // Optional leading '-'
        if chars[i] == '-' {
            if i + 1 >= chars.len() {
                return None;
            }
            let next = chars[i + 1];
            if !(next.is_ascii_digit() || next == '.') {
                return None;
            }
            i += 1;
        }

        let mut saw_digit = false;
        let mut saw_dot = false;

        // Leading digits
        while i < chars.len() && chars[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }

        // Optional decimal part: '.' digits+
        if i < chars.len() && chars[i] == '.' {
            saw_dot = true;
            i += 1;
            let frac_start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                saw_digit = true;
                i += 1;
            }
            // Require at least one digit after '.' if '.' is present.
            if i == frac_start {
                return None;
            }
        }

        if !saw_digit {
            return None;
        }

        // Optional exponent: e[+/-]? (digits+ | digits* '.' digits+)
        let mut saw_exp = false;
        if i < chars.len() && matches!(chars[i], 'e' | 'E') {
            saw_exp = true;
            i += 1;
            if i < chars.len() && matches!(chars[i], '+' | '-') {
                i += 1;
            }

            let exp_start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            if i < chars.len() && chars[i] == '.' {
                i += 1;
                let exp_frac_start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if i == exp_frac_start {
                    return None;
                }
            }
            if i == exp_start {
                return None;
            }
        }

        // Optional suffix for floats: D/F
        let mut saw_suffix = false;
        if i < chars.len() && matches!(chars[i], 'd' | 'D' | 'f' | 'F') {
            saw_suffix = true;
            i += 1;
        }

        let is_float = saw_dot || saw_exp || saw_suffix;
        if !is_float {
            // Integer tokens cannot contain exponent/suffix/dot; we've already excluded dot/exp/suffix.
        }

        // Boundary: if followed by REGULAR_ID char, lexed as REGULAR_ID.
        if i < chars.len() && is_regular_id_char(chars[i]) {
            return None;
        }

        Some(i)
    }

    fn is_reference_keyword_ident(token: &str) -> bool {
        // SQL keywords can be used as identifiers
        // (see .regular_id. alternatives in SQLParser.g4). sqlparser does
        // not, so we selectively quote these only when they appear in identifier
        // positions (LHS of relation expr, or function-arg identifiers).
        matches!(
            token.to_ascii_lowercase().as_str(),
            "or" | "and"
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
        let next_sig = if k < chars.len() {
            Some(chars[k])
        } else {
            None
        };

        // Function arg: (ident, ...) or (ident)
        if matches!(prev_sig, None | Some('(') | Some(','))
            && matches!(next_sig, Some(',') | Some(')'))
        {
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

                if let Some(end) = scan_reference_numeric_token(&chars, i) {
                    for ch in &chars[i..end] {
                        out.push(*ch);
                    }
                    i = end;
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
                    } else if is_reference_keyword_ident(&token) {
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

/// allow C-style escaping for quotes inside SQL string literals:
/// - in single-quoted strings: `\'` is treated as a literal `'` (rewritten as `''`)
/// - in double-quoted strings: `\"` is treated as a literal `"` and the string is
///   normalized to a single-quoted SQL string (double-quoted strings are also supported)
///
/// Other backslash sequences (notably `\%` / `\_` for LIKE) are preserved.
pub(super) fn normalize_reference_string_escapes(sql: &str) -> String {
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
                    // treat `"`-quoted strings as string literals, but normalize to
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
                    // preserve backslashes in string values (except for explicit quote escapes).
                    // MySqlDialect will unescape backslashes in string literals, so emit `\\` to keep a
                    // literal `\` in the parsed value.
                    if i + 1 < chars.len() && chars[i + 1] == '"' {
                        // Allow \" -> " (also used in tests).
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
                        // Treat `\'` as a literal `'` in the source but escape it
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
