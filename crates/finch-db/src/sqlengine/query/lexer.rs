use finch_types::{Status, ZResult};
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(super) enum Keyword {
    Or,
    And,
    Not,
    In,
    ContainAll,
    ContainAny,
    Between,
    Like,
    Where,
    Select,
    From,
    As,
    Order,
    By,
    Asc,
    Desc,
    Limit,
    True,
    False,
    Is,
    Null,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(super) enum Symbol {
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Solidus,
    Asterisk,
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TokenKind {
    Keyword(Keyword),
    Symbol(Symbol),
    Ident(String),
    Int(String),
    Float(String),
    StringLiteral(String),
    VectorLiteral(String),
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub(super) struct Token {
    pub(super) kind: TokenKind,
    pub(super) start: usize,
    pub(super) end: usize,
}

pub(super) struct Lexer<'a> {
    input: &'a str,
    bytes: &'a [u8],
    i: usize,
}

impl<'a> Lexer<'a> {
    pub(super) fn new(input: &'a str) -> Self {
        Lexer {
            input,
            bytes: input.as_bytes(),
            i: 0,
        }
    }

    pub(super) fn lex_all(mut self) -> ZResult<Vec<Token>> {
        let mut out: Vec<Token> = Vec::new();
        while self.skip_ws_and_comments()? {
            // keep skipping
        }
        while self.i < self.bytes.len() {
            if self.skip_ws_and_comments()? {
                continue;
            }
            if self.i >= self.bytes.len() {
                break;
            }
            out.push(self.lex_one()?);
        }
        Ok(out)
    }

    fn skip_ws_and_comments(&mut self) -> ZResult<bool> {
        let mut progressed = false;
        while self.i < self.bytes.len() {
            // Whitespace
            if self.bytes[self.i].is_ascii_whitespace() {
                progressed = true;
                self.i += 1;
                continue;
            }

            // Line comment: --
            if self.bytes[self.i] == b'-'
                && self.i + 1 < self.bytes.len()
                && self.bytes[self.i + 1] == b'-'
            {
                progressed = true;
                self.i += 2;
                while self.i < self.bytes.len() && self.bytes[self.i] != b'\n' {
                    self.i += 1;
                }
                continue;
            }

            // Block comment: /* ... */
            if self.bytes[self.i] == b'/'
                && self.i + 1 < self.bytes.len()
                && self.bytes[self.i + 1] == b'*'
            {
                progressed = true;
                self.i += 2;
                let mut found = false;
                while self.i + 1 < self.bytes.len() {
                    if self.bytes[self.i] == b'*' && self.bytes[self.i + 1] == b'/' {
                        self.i += 2;
                        found = true;
                        break;
                    }
                    self.i += 1;
                }
                if !found {
                    return Err(Status::invalid_argument("syntax error"));
                }
                continue;
            }

            break;
        }
        Ok(progressed)
    }

    fn lex_one(&mut self) -> ZResult<Token> {
        let start = self.i;
        let b = self.bytes[self.i];

        // Attempt VECTOR token: `[` <numbers/commas/spaces> `]` with no nested '['.
        // If it doesn't match, fall back to LBracket symbol (used for matrix literals).
        if b == b'[' {
            if let Some(end) = self.scan_vector_literal(start) {
                self.i = end;
                let lit = self.input[start..end].to_string();
                return Ok(Token {
                    kind: TokenKind::VectorLiteral(lit),
                    start,
                    end,
                });
            }
            self.i += 1;
            return Ok(Token {
                kind: TokenKind::Symbol(Symbol::LBracket),
                start,
                end: self.i,
            });
        }

        // 2-char operators
        if self.i + 1 < self.bytes.len() {
            let b2 = self.bytes[self.i + 1];
            if b == b'!' && b2 == b'=' {
                self.i += 2;
                return Ok(Token {
                    kind: TokenKind::Symbol(Symbol::Ne),
                    start,
                    end: self.i,
                });
            }
            if b == b'<' && b2 == b'=' {
                self.i += 2;
                return Ok(Token {
                    kind: TokenKind::Symbol(Symbol::Le),
                    start,
                    end: self.i,
                });
            }
            if b == b'>' && b2 == b'=' {
                self.i += 2;
                return Ok(Token {
                    kind: TokenKind::Symbol(Symbol::Ge),
                    start,
                    end: self.i,
                });
            }
        }

        // Single-char symbols
        let sym = match b {
            b'(' => Some(Symbol::LParen),
            b')' => Some(Symbol::RParen),
            b']' => Some(Symbol::RBracket),
            b',' => Some(Symbol::Comma),
            b';' => Some(Symbol::Semi),
            b'/' => Some(Symbol::Solidus),
            b'*' => Some(Symbol::Asterisk),
            b'=' => Some(Symbol::Eq),
            b'<' => Some(Symbol::Lt),
            b'>' => Some(Symbol::Gt),
            _ => None,
        };
        if let Some(sym) = sym {
            self.i += 1;
            return Ok(Token {
                kind: TokenKind::Symbol(sym),
                start,
                end: self.i,
            });
        }

        // String literals: '...' or "..."
        if b == b'\'' || b == b'"' {
            let quote = b;
            self.i += 1;
            while self.i < self.bytes.len() {
                let c = self.bytes[self.i];
                if c == b'\\' {
                    // skip escaped char (any)
                    self.i = (self.i + 2).min(self.bytes.len());
                    continue;
                }
                if c == quote {
                    // reject SQL-standard quote-doubling.
                    if self.i + 1 < self.bytes.len() && self.bytes[self.i + 1] == quote {
                        return Err(Status::invalid_argument("syntax error"));
                    }
                    self.i += 1;
                    let lit = self.input[start..self.i].to_string();
                    return Ok(Token {
                        kind: TokenKind::StringLiteral(lit),
                        start,
                        end: self.i,
                    });
                }
                self.i += 1;
            }
            return Err(Status::invalid_argument("syntax error"));
        }

        // Numbers (int/float). Prefer int when ambiguous.
        if b == b'-' || b.is_ascii_digit() || b == b'.' {
            if let Some((kind, end)) = self.scan_number(start) {
                self.i = end;
                return Ok(Token { kind, start, end });
            }
        }

        // Ident / keyword (REGULAR_ID)
        if is_regular_id_char(b) {
            let mut end = self.i + 1;
            while end < self.bytes.len() && is_regular_id_char(self.bytes[end]) {
                end += 1;
            }
            self.i = end;
            let raw = &self.input[start..end];
            let upper = raw.to_ascii_uppercase();
            if let Some(kw) = keyword_from_upper(upper.as_str()) {
                return Ok(Token {
                    kind: TokenKind::Keyword(kw),
                    start,
                    end,
                });
            }
            return Ok(Token {
                kind: TokenKind::Ident(raw.to_string()),
                start,
                end,
            });
        }

        Err(Status::invalid_argument("syntax error"))
    }

    fn scan_vector_literal(&self, start: usize) -> Option<usize> {
        let mut i = start + 1;
        while i < self.bytes.len() {
            let c = self.bytes[i];
            if c == b']' {
                return Some(i + 1);
            }
            // Reject nested vectors/matrices at this lexer level.
            if c == b'[' {
                return None;
            }
            if !(c.is_ascii_whitespace() || c.is_ascii_digit() || matches!(c, b'-' | b'.' | b',')) {
                return None;
            }
            i += 1;
        }
        None
    }

    fn scan_number(&self, start: usize) -> Option<(TokenKind, usize)> {
        let bytes = self.bytes;
        let mut i = start;

        // Optional leading '-'
        if i < bytes.len() && bytes[i] == b'-' {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }

        // Parse the base FLOAT_FRAGMENT: UNSIGNED_INTEGER* '.'? UNSIGNED_INTEGER+
        let mut j = i;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        let saw_leading_digits = j > i;

        let mut saw_dot = false;
        if j < bytes.len() && bytes[j] == b'.' {
            saw_dot = true;
            j += 1;
            let after_dot = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j == after_dot {
                // Need digits after '.' (disallow `1.` and `-.`).
                return None;
            }
        } else {
            // No dot: must have at least one digit total.
            if !saw_leading_digits {
                return None;
            }
        }

        let mut saw_exp = false;
        if j < bytes.len() && matches!(bytes[j], b'e' | b'E') {
            saw_exp = true;
            j += 1;
            if j < bytes.len() && matches!(bytes[j], b'+' | b'-') {
                j += 1;
            }

            // Exponent uses (FLOAT_FRAGMENT | UNSIGNED_INTEGER_FRAGMENT).
            let exp_start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            let exp_has_leading_digits = j > exp_start;
            if j < bytes.len() && bytes[j] == b'.' {
                j += 1;
                let after_dot = j;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j == after_dot {
                    return None;
                }
            } else if !exp_has_leading_digits {
                return None;
            }
        }

        let mut saw_suffix = false;
        if j < bytes.len() && matches!(bytes[j], b'd' | b'D' | b'f' | b'F') {
            saw_suffix = true;
            j += 1;
        }

        if j < bytes.len() && is_regular_id_char(bytes[j]) {
            // Boundary: lexed as REGULAR_ID.
            return None;
        }

        // Prefer INTEGER token when there is no float/exponent/suffix and the
        // token started with at least one digit (avoid treating `.1` as int).
        let is_float = saw_dot || saw_exp || saw_suffix || !saw_leading_digits;
        if !is_float {
            return Some((TokenKind::Int(self.input[start..j].to_string()), j));
        }
        Some((TokenKind::Float(self.input[start..j].to_string()), j))
    }
}

fn is_regular_id_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn keyword_from_upper(s: &str) -> Option<Keyword> {
    Some(match s {
        "OR" => Keyword::Or,
        "AND" => Keyword::And,
        "NOT" => Keyword::Not,
        "IN" => Keyword::In,
        "CONTAIN_ALL" => Keyword::ContainAll,
        "CONTAIN_ANY" => Keyword::ContainAny,
        "BETWEEN" => Keyword::Between,
        "LIKE" => Keyword::Like,
        "WHERE" => Keyword::Where,
        "SELECT" => Keyword::Select,
        "FROM" => Keyword::From,
        "AS" => Keyword::As,
        "ORDER" => Keyword::Order,
        "BY" => Keyword::By,
        "ASC" => Keyword::Asc,
        "DESC" => Keyword::Desc,
        "LIMIT" => Keyword::Limit,
        "TRUE" => Keyword::True,
        "FALSE" => Keyword::False,
        "IS" => Keyword::Is,
        "NULL" => Keyword::Null,
        _ => return None,
    })
}
