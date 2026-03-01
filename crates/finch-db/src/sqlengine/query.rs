//! reference-style SQL SELECT parser (Rust-native).
//!
//! reference uses an ANTLR grammar (`SQLLexer.g4` / `SQLParser.g4`) to parse a small
//! SQL subset:
//! `SELECT ... FROM ... [WHERE ...] [ORDER BY ...] [LIMIT n]`
//!
//! Finch reimplements the same surface in Rust with a small hand-rolled
//! tokenizer + recursive-descent parser.

use finch_types::{Status, ZResult};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlSelect {
    pub table: String,
    pub selected: Vec<SelectItem>,
    pub where_expr: Option<LogicExpr>,
    pub order_by: Vec<OrderByItem>,
    /// reference parity: LIMIT accepts a signed integer; values <= 0 behave as "unset"
    /// (QueryAnalyzer defaults topN when limit <= 0).
    pub limit: Option<i32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectItem {
    Asterisk,
    Field { name: String, alias: Option<String> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderByItem {
    pub field: String,
    pub desc: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogicExpr {
    Rel(RelExpr),
    And(Box<LogicExpr>, Box<LogicExpr>),
    Or(Box<LogicExpr>, Box<LogicExpr>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelExpr {
    Compare {
        lhs: ValueExpr,
        op: CmpOp,
        rhs: ValueExpr,
    },
    Like {
        field: ValueExpr,
        pattern: ValueExpr,
    },
    InList {
        field: ValueExpr,
        negated: bool,
        values: Vec<ValueExpr>,
    },
    Contain {
        field: ValueExpr,
        op: ContainOp,
        negated: bool,
        values: Vec<ValueExpr>,
    },
    IsNull {
        field: ValueExpr,
        negated: bool,
    },
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ContainOp {
    All,
    Any,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueExpr {
    Ident(String),
    FunctionCall { name: String, args: Vec<ValueExpr> },
    Int(String),
    Float(String),
    StringLiteral(String),
    BoolLiteral(bool),
    VectorLiteral(String),
    MatrixLiteral(Vec<String>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorCond {
    pub field: String,
    pub literal: VectorLiteral,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorLiteral {
    Vector(String),
    Matrix(Vec<String>),
}

impl SqlSelect {
    pub fn parse(sql: &str) -> ZResult<Self> {
        Parser::new(sql).parse_compilation_unit_first_select()
    }
}

impl LogicExpr {
    /// Split out an optional vector condition and return the remaining (scalar) logic expr.
    ///
    /// reference parity: a vector condition must not have an `OR` ancestor.
    pub fn split_vector_condition(self) -> ZResult<(Option<VectorCond>, Option<LogicExpr>)> {
        fn contains_vector_cond(expr: &LogicExpr) -> bool {
            match expr {
                LogicExpr::Rel(r) => r.is_vector_condition().is_some(),
                LogicExpr::And(a, b) | LogicExpr::Or(a, b) => {
                    contains_vector_cond(a.as_ref()) || contains_vector_cond(b.as_ref())
                }
            }
        }

        fn remove(expr: LogicExpr) -> ZResult<(Option<VectorCond>, Option<LogicExpr>)> {
            match expr {
                LogicExpr::Or(a, b) => {
                    // Any vector cond under OR is invalid.
                    if contains_vector_cond(a.as_ref()) || contains_vector_cond(b.as_ref()) {
                        return Err(Status::invalid_argument("vector condition must NOT be OR ancestor."));
                    }
                    Ok((None, Some(LogicExpr::Or(a, b))))
                }
                LogicExpr::And(a, b) => {
                    let (va, ra) = remove(*a)?;
                    let (vb, rb) = remove(*b)?;
                    if va.is_some() && vb.is_some() {
                        return Err(Status::invalid_argument("only one vector condition is supported"));
                    }
                    let v = va.or(vb);
                    let rem = match (ra, rb) {
                        (None, None) => None,
                        (Some(x), None) | (None, Some(x)) => Some(x),
                        (Some(x), Some(y)) => Some(LogicExpr::And(Box::new(x), Box::new(y))),
                    };
                    Ok((v, rem))
                }
                LogicExpr::Rel(rel) => {
                    if let Some(vc) = rel.is_vector_condition() {
                        Ok((Some(vc), None))
                    } else {
                        Ok((None, Some(LogicExpr::Rel(rel))))
                    }
                }
            }
        }

        remove(self)
    }

    pub fn to_filter_string(&self) -> String {
        fn prec(e: &LogicExpr) -> u8 {
            match e {
                LogicExpr::Or(_, _) => 1,
                LogicExpr::And(_, _) => 2,
                LogicExpr::Rel(_) => 3,
            }
        }

        fn fmt(e: &LogicExpr, parent_prec: u8, out: &mut String) {
            let my_prec = prec(e);
            let need_paren = my_prec < parent_prec;
            if need_paren {
                out.push('(');
            }
            match e {
                LogicExpr::Rel(r) => out.push_str(r.to_filter_string().as_str()),
                LogicExpr::And(a, b) => {
                    fmt(a, my_prec, out);
                    out.push_str(" AND ");
                    fmt(b, my_prec, out);
                }
                LogicExpr::Or(a, b) => {
                    fmt(a, my_prec, out);
                    out.push_str(" OR ");
                    fmt(b, my_prec, out);
                }
            }
            if need_paren {
                out.push(')');
            }
        }

        let mut s = String::new();
        fmt(self, 0, &mut s);
        s
    }
}

impl RelExpr {
    fn is_vector_condition(&self) -> Option<VectorCond> {
        match self {
            RelExpr::Compare { lhs, op: CmpOp::Eq, rhs } => {
                let ValueExpr::Ident(field) = lhs else { return None; };
                match rhs {
                    ValueExpr::VectorLiteral(v) => Some(VectorCond {
                        field: field.clone(),
                        literal: VectorLiteral::Vector(v.clone()),
                    }),
                    ValueExpr::MatrixLiteral(vs) => Some(VectorCond {
                        field: field.clone(),
                        literal: VectorLiteral::Matrix(vs.clone()),
                    }),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub fn to_filter_string(&self) -> String {
        match self {
            RelExpr::Compare { lhs, op, rhs } => format!("{} {} {}", lhs.to_filter_string(), op.to_filter_string(), rhs.to_filter_string()),
            RelExpr::Like { field, pattern } => format!("{} LIKE {}", field.to_filter_string(), pattern.to_filter_string()),
            RelExpr::InList { field, negated, values } => {
                let mut s = String::new();
                s.push_str(field.to_filter_string().as_str());
                if *negated {
                    s.push_str(" NOT IN (");
                } else {
                    s.push_str(" IN (");
                }
                for (i, v) in values.iter().enumerate() {
                    if i != 0 {
                        s.push_str(", ");
                    }
                    s.push_str(v.to_filter_string().as_str());
                }
                s.push(')');
                s
            }
            RelExpr::Contain { field, op, negated, values } => {
                let mut s = String::new();
                s.push_str(field.to_filter_string().as_str());
                if *negated {
                    s.push_str(" NOT ");
                } else {
                    s.push(' ');
                }
                s.push_str(match op {
                    ContainOp::All => "CONTAIN_ALL",
                    ContainOp::Any => "CONTAIN_ANY",
                });
                s.push_str(" (");
                for (i, v) in values.iter().enumerate() {
                    if i != 0 {
                        s.push_str(", ");
                    }
                    s.push_str(v.to_filter_string().as_str());
                }
                s.push(')');
                s
            }
            RelExpr::IsNull { field, negated } => {
                if *negated {
                    format!("{} IS NOT NULL", field.to_filter_string())
                } else {
                    format!("{} IS NULL", field.to_filter_string())
                }
            }
        }
    }
}

impl CmpOp {
    fn to_filter_string(self) -> &'static str {
        match self {
            CmpOp::Eq => "=",
            CmpOp::Ne => "!=",
            CmpOp::Lt => "<",
            CmpOp::Gt => ">",
            CmpOp::Le => "<=",
            CmpOp::Ge => ">=",
        }
    }
}

impl ValueExpr {
    pub fn to_filter_string(&self) -> String {
        match self {
            ValueExpr::Ident(s) => s.clone(),
            ValueExpr::FunctionCall { name, args } => {
                let mut s = String::new();
                s.push_str(name.as_str());
                s.push('(');
                for (i, a) in args.iter().enumerate() {
                    if i != 0 {
                        s.push_str(", ");
                    }
                    s.push_str(a.to_filter_string().as_str());
                }
                s.push(')');
                s
            }
            ValueExpr::Int(s) => s.clone(),
            ValueExpr::Float(s) => s.clone(),
            ValueExpr::StringLiteral(s) => s.clone(),
            ValueExpr::BoolLiteral(b) => {
                if *b { "true".to_string() } else { "false".to_string() }
            }
            ValueExpr::VectorLiteral(s) => s.clone(),
            ValueExpr::MatrixLiteral(vs) => {
                let mut s = String::new();
                s.push('[');
                for (i, v) in vs.iter().enumerate() {
                    if i != 0 {
                        s.push_str(", ");
                    }
                    s.push_str(v.as_str());
                }
                s.push(']');
                s
            }
        }
    }
}

// ── Lexer ────────────────────────────────────────────────────────────────────

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Keyword {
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
enum Symbol {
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
enum TokenKind {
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
struct Token {
    kind: TokenKind,
    start: usize,
    end: usize,
}

struct Lexer<'a> {
    input: &'a str,
    bytes: &'a [u8],
    i: usize,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a str) -> Self {
        Lexer {
            input,
            bytes: input.as_bytes(),
            i: 0,
        }
    }

    fn lex_all(mut self) -> ZResult<Vec<Token>> {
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
            if self.bytes[self.i] == b'-' && self.i + 1 < self.bytes.len() && self.bytes[self.i + 1] == b'-' {
                progressed = true;
                self.i += 2;
                while self.i < self.bytes.len() && self.bytes[self.i] != b'\n' {
                    self.i += 1;
                }
                continue;
            }

            // Block comment: /* ... */
            if self.bytes[self.i] == b'/' && self.i + 1 < self.bytes.len() && self.bytes[self.i + 1] == b'*' {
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
                return Ok(Token { kind: TokenKind::VectorLiteral(lit), start, end });
            }
            self.i += 1;
            return Ok(Token { kind: TokenKind::Symbol(Symbol::LBracket), start, end: self.i });
        }

        // 2-char operators
        if self.i + 1 < self.bytes.len() {
            let b2 = self.bytes[self.i + 1];
            if b == b'!' && b2 == b'=' {
                self.i += 2;
                return Ok(Token { kind: TokenKind::Symbol(Symbol::Ne), start, end: self.i });
            }
            if b == b'<' && b2 == b'=' {
                self.i += 2;
                return Ok(Token { kind: TokenKind::Symbol(Symbol::Le), start, end: self.i });
            }
            if b == b'>' && b2 == b'=' {
                self.i += 2;
                return Ok(Token { kind: TokenKind::Symbol(Symbol::Ge), start, end: self.i });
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
            return Ok(Token { kind: TokenKind::Symbol(sym), start, end: self.i });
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
                    // reference lexer parity: reject SQL-standard quote-doubling.
                    if self.i + 1 < self.bytes.len() && self.bytes[self.i + 1] == quote {
                        return Err(Status::invalid_argument("syntax error"));
                    }
                    self.i += 1;
                    let lit = self.input[start..self.i].to_string();
                    return Ok(Token { kind: TokenKind::StringLiteral(lit), start, end: self.i });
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
                return Ok(Token { kind: TokenKind::Keyword(kw), start, end });
            }
            return Ok(Token { kind: TokenKind::Ident(raw.to_string()), start, end });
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
            if !(c.is_ascii_whitespace()
                || c.is_ascii_digit()
                || matches!(c, b'-' | b'.' | b','))
            {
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
            // Boundary: reference would have lexed this as REGULAR_ID.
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

// ── Parser ───────────────────────────────────────────────────────────────────

struct Parser<'a> {
    input: &'a str,
    tokens: Vec<Token>,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        let tokens = Lexer::new(input).lex_all().unwrap_or_default();
        Parser { input, tokens, pos: 0 }
    }

    fn parse_compilation_unit_first_select(mut self) -> ZResult<SqlSelect> {
        // Re-lex with proper error surfacing.
        self.tokens = Lexer::new(self.input).lex_all()?;

        // compilation_unit : (unit_statement (SOLIDUS | SEMI)?)+ EOF
        // unit_statement   : dql_statement
        // dql_statement    : select_statement
        let first = self.parse_select_statement()?;

        // Optional delimiter(s): ';' or '/'
        while self.consume_symbol(Symbol::Semi) || self.consume_symbol(Symbol::Solidus) {
            // allow multiple
        }

        // Parse and ignore any remaining statements (reference parser returns the first SQLInfo).
        while self.pos < self.tokens.len() {
            // Delimiters between statements are optional in reference's grammar.
            // The next statement must begin with SELECT.
            if !matches!(self.peek(), Some(TokenKind::Keyword(Keyword::Select))) {
                return Err(Status::invalid_argument("syntax error"));
            }
            let _ = self.parse_select_statement()?;
            while self.consume_symbol(Symbol::Semi) || self.consume_symbol(Symbol::Solidus) {
                // allow multiple
            }
        }

        Ok(first)
    }

    fn parse_select_statement(&mut self) -> ZResult<SqlSelect> {
        self.expect_keyword(Keyword::Select)?;
        let selected = self.parse_selected_elements()?;
        self.expect_keyword(Keyword::From)?;
        let table = self.parse_identifier_string()?;

        let where_expr = if self.consume_keyword(Keyword::Where) {
            Some(self.parse_logic_expr()?)
        } else {
            None
        };

        let order_by = if self.consume_keyword(Keyword::Order) {
            self.expect_keyword(Keyword::By)?;
            self.parse_order_by_clause()?
        } else {
            Vec::new()
        };

        let limit = if self.consume_keyword(Keyword::Limit) {
            let n = self.parse_int_i32()?;
            Some(n)
        } else {
            None
        };

        Ok(SqlSelect {
            table,
            selected,
            where_expr,
            order_by,
            limit,
        })
    }

    fn parse_selected_elements(&mut self) -> ZResult<Vec<SelectItem>> {
        let mut out: Vec<SelectItem> = Vec::new();
        loop {
            out.push(self.parse_selected_element()?);
            if !self.consume_symbol(Symbol::Comma) {
                break;
            }
        }
        if out.is_empty() {
            return Err(Status::invalid_argument("syntax error"));
        }
        Ok(out)
    }

    fn parse_selected_element(&mut self) -> ZResult<SelectItem> {
        if self.consume_symbol(Symbol::Asterisk) {
            return Ok(SelectItem::Asterisk);
        }
        let name = self.parse_identifier_string()?;
        let alias = if self.consume_keyword(Keyword::As) {
            Some(self.parse_identifier_string()?)
        } else {
            // Optional bare alias: <field> <alias>, but only when the next token is an identifier-like.
            if self.peek_is_identifier_like() {
                Some(self.parse_identifier_string()?)
            } else {
                None
            }
        };
        Ok(SelectItem::Field { name, alias })
    }

    fn parse_order_by_clause(&mut self) -> ZResult<Vec<OrderByItem>> {
        let mut out: Vec<OrderByItem> = Vec::new();
        loop {
            let field = self.parse_identifier_string()?;
            let desc = if self.consume_keyword(Keyword::Desc) {
                true
            } else {
                let _ = self.consume_keyword(Keyword::Asc);
                false
            };
            out.push(OrderByItem { field, desc });
            if !self.consume_symbol(Symbol::Comma) {
                break;
            }
        }
        Ok(out)
    }

    // ── WHERE logic_expr ───────────────────────────────────────────────────

    fn parse_logic_expr(&mut self) -> ZResult<LogicExpr> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> ZResult<LogicExpr> {
        let mut left = self.parse_and()?;
        while self.consume_keyword(Keyword::Or) {
            let right = self.parse_and()?;
            left = LogicExpr::Or(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> ZResult<LogicExpr> {
        let mut left = self.parse_primary_logic()?;
        while self.consume_keyword(Keyword::And) {
            let right = self.parse_primary_logic()?;
            left = LogicExpr::And(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_primary_logic(&mut self) -> ZResult<LogicExpr> {
        if self.consume_symbol(Symbol::LParen) {
            let inner = self.parse_logic_expr()?;
            self.expect_symbol(Symbol::RParen)?;
            return Ok(inner);
        }
        Ok(LogicExpr::Rel(self.parse_relation_expr()?))
    }

    fn parse_relation_expr(&mut self) -> ZResult<RelExpr> {
        let left = self.parse_rel_expr_left()?;

        // IS [NOT] NULL
        if self.consume_keyword(Keyword::Is) {
            // reference grammar: identifier IS NOT? NULL (function_call is not allowed here).
            if matches!(left, ValueExpr::FunctionCall { .. }) {
                return Err(Status::invalid_argument("syntax error"));
            }
            let negated = self.consume_keyword(Keyword::Not);
            self.expect_keyword(Keyword::Null)?;
            return Ok(RelExpr::IsNull { field: left, negated });
        }

        // LIKE
        if self.consume_keyword(Keyword::Like) {
            // reference grammar: identifier LIKE value_expr (function_call is not allowed here).
            if matches!(left, ValueExpr::FunctionCall { .. }) {
                return Err(Status::invalid_argument("syntax error"));
            }
            let pat = self.parse_value_expr()?;
            return Ok(RelExpr::Like { field: left, pattern: pat });
        }

        // NOT? IN (...)
        let negated = self.consume_keyword(Keyword::Not);
        if self.consume_keyword(Keyword::In) {
            // reference grammar: identifier NOT? IN (...) (function_call is not allowed here).
            if matches!(left, ValueExpr::FunctionCall { .. }) {
                return Err(Status::invalid_argument("syntax error"));
            }
            self.expect_symbol(Symbol::LParen)?;
            let values = self.parse_in_list_values()?;
            self.expect_symbol(Symbol::RParen)?;
            return Ok(RelExpr::InList { field: left, negated, values });
        }

        // NOT? CONTAIN_*(...)
        let op = if self.consume_keyword(Keyword::ContainAll) {
            Some(ContainOp::All)
        } else if self.consume_keyword(Keyword::ContainAny) {
            Some(ContainOp::Any)
        } else {
            None
        };
        if let Some(op) = op {
            // reference grammar: identifier NOT? CONTAIN_* (...) (function_call is not allowed here).
            if matches!(left, ValueExpr::FunctionCall { .. }) {
                return Err(Status::invalid_argument("syntax error"));
            }
            self.expect_symbol(Symbol::LParen)?;
            let values = if self.peek_symbol(Symbol::RParen) {
                Vec::new()
            } else {
                self.parse_in_list_values()?
            };
            self.expect_symbol(Symbol::RParen)?;
            return Ok(RelExpr::Contain { field: left, op, negated, values });
        }

        // Comparison operator
        let op = self.parse_cmp_op()?;
        let right = self.parse_value_expr()?;
        Ok(RelExpr::Compare { lhs: left, op, rhs: right })
    }

    fn parse_rel_expr_left(&mut self) -> ZResult<ValueExpr> {
        let name = self.parse_identifier_string()?;
        if self.consume_symbol(Symbol::LParen) {
            let mut args: Vec<ValueExpr> = Vec::new();
            if !self.peek_symbol(Symbol::RParen) {
                loop {
                    args.push(self.parse_function_value_expr()?);
                    if !self.consume_symbol(Symbol::Comma) {
                        break;
                    }
                }
            }
            self.expect_symbol(Symbol::RParen)?;
            return Ok(ValueExpr::FunctionCall { name, args });
        }
        Ok(ValueExpr::Ident(name))
    }

    fn parse_function_value_expr(&mut self) -> ZResult<ValueExpr> {
        // function_value_expr : value_expr | identifier
        match self.peek() {
            Some(TokenKind::Int(_))
            | Some(TokenKind::Float(_))
            | Some(TokenKind::StringLiteral(_))
            | Some(TokenKind::VectorLiteral(_))
            | Some(TokenKind::Keyword(Keyword::True | Keyword::False)) => self.parse_value_expr(),
            _ => {
                let name = self.parse_identifier_string()?;
                Ok(ValueExpr::Ident(name))
            }
        }
    }

    fn parse_value_expr(&mut self) -> ZResult<ValueExpr> {
        // value_expr : constant | function_call
        // function_call starts with identifier followed by '('.
        if self.peek_is_identifier_like() {
            if self.peek_ahead_symbol(1, Symbol::LParen) {
                return self.parse_rel_expr_left();
            }
        }
        self.parse_constant()
    }

    fn parse_constant(&mut self) -> ZResult<ValueExpr> {
        match self.next() {
            Some(TokenKind::Int(s)) => Ok(ValueExpr::Int(s)),
            Some(TokenKind::Float(s)) => Ok(ValueExpr::Float(s)),
            Some(TokenKind::StringLiteral(s)) => Ok(ValueExpr::StringLiteral(s)),
            Some(TokenKind::VectorLiteral(s)) => Ok(ValueExpr::VectorLiteral(s)),
            Some(TokenKind::Keyword(Keyword::True)) => Ok(ValueExpr::BoolLiteral(true)),
            Some(TokenKind::Keyword(Keyword::False)) => Ok(ValueExpr::BoolLiteral(false)),
            Some(TokenKind::Symbol(Symbol::LBracket)) => {
                // matrix: '[' VECTOR (',' VECTOR)* ']'
                let mut vecs: Vec<String> = Vec::new();
                let first = match self.next() {
                    Some(TokenKind::VectorLiteral(v)) => v,
                    _ => return Err(Status::invalid_argument("syntax error")),
                };
                vecs.push(first);
                while self.consume_symbol(Symbol::Comma) {
                    match self.next() {
                        Some(TokenKind::VectorLiteral(v)) => vecs.push(v),
                        _ => return Err(Status::invalid_argument("syntax error")),
                    }
                }
                self.expect_symbol(Symbol::RBracket)?;
                Ok(ValueExpr::MatrixLiteral(vecs))
            }
            _ => Err(Status::invalid_argument("syntax error")),
        }
    }

    fn parse_in_list_values(&mut self) -> ZResult<Vec<ValueExpr>> {
        let mut out: Vec<ValueExpr> = Vec::new();
        loop {
            out.push(self.parse_in_list_value()?);
            if !self.consume_symbol(Symbol::Comma) {
                break;
            }
        }
        if out.is_empty() {
            return Err(Status::invalid_argument("syntax error"));
        }
        Ok(out)
    }

    fn parse_in_list_value(&mut self) -> ZResult<ValueExpr> {
        match self.peek() {
            Some(TokenKind::Int(_))
            | Some(TokenKind::Float(_))
            | Some(TokenKind::StringLiteral(_))
            | Some(TokenKind::Keyword(Keyword::True | Keyword::False)) => self.parse_constant(),
            _ => Err(Status::invalid_argument("syntax error")),
        }
    }

    fn parse_cmp_op(&mut self) -> ZResult<CmpOp> {
        match self.next() {
            Some(TokenKind::Symbol(Symbol::Eq)) => Ok(CmpOp::Eq),
            Some(TokenKind::Symbol(Symbol::Ne)) => Ok(CmpOp::Ne),
            Some(TokenKind::Symbol(Symbol::Lt)) => Ok(CmpOp::Lt),
            Some(TokenKind::Symbol(Symbol::Gt)) => Ok(CmpOp::Gt),
            Some(TokenKind::Symbol(Symbol::Le)) => Ok(CmpOp::Le),
            Some(TokenKind::Symbol(Symbol::Ge)) => Ok(CmpOp::Ge),
            _ => Err(Status::invalid_argument("syntax error")),
        }
    }

    // ── Token helpers ─────────────────────────────────────────────────────

    fn keyword_can_be_identifier(kw: Keyword) -> bool {
        // reference parity: `regular_id` includes some keywords in identifier positions.
        // See reference `SQLParser.g4` regular_id rule.
        matches!(
            kw,
            Keyword::Or
                | Keyword::And
                | Keyword::Not
                | Keyword::In
                | Keyword::Between
                | Keyword::Like
                | Keyword::Where
                | Keyword::Select
                | Keyword::As
                | Keyword::By
                | Keyword::Order
                | Keyword::Asc
                | Keyword::Desc
                | Keyword::Limit
        )
    }

    fn peek(&self) -> Option<TokenKind> {
        self.tokens.get(self.pos).map(|t| t.kind.clone())
    }

    fn peek_tok(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<TokenKind> {
        let t = self.tokens.get(self.pos)?.kind.clone();
        self.pos += 1;
        Some(t)
    }

    fn next_tok(&mut self) -> Option<Token> {
        let t = self.tokens.get(self.pos)?.clone();
        self.pos += 1;
        Some(t)
    }

    fn peek_symbol(&self, sym: Symbol) -> bool {
        matches!(self.peek(), Some(TokenKind::Symbol(s)) if s == sym)
    }

    fn peek_ahead_symbol(&self, ahead: usize, sym: Symbol) -> bool {
        matches!(self.tokens.get(self.pos + ahead).map(|t| &t.kind), Some(TokenKind::Symbol(s)) if *s == sym)
    }

    fn peek_is_identifier_like(&self) -> bool {
        match self.peek_tok().map(|t| &t.kind) {
            Some(TokenKind::Ident(_)) => true,
            Some(TokenKind::Keyword(k)) => Self::keyword_can_be_identifier(*k),
            _ => false,
        }
    }

    fn parse_identifier_string(&mut self) -> ZResult<String> {
        let tok = self
            .next_tok()
            .ok_or_else(|| Status::invalid_argument("syntax error"))?;
        match tok.kind {
            TokenKind::Ident(s) => Ok(s),
            TokenKind::Keyword(k) if Self::keyword_can_be_identifier(k) => Ok(
                self.input
                    .get(tok.start..tok.end)
                    .ok_or_else(|| Status::invalid_argument("syntax error"))?
                    .to_string(),
            ),
            _ => Err(Status::invalid_argument("syntax error")),
        }
    }

    fn parse_int_i32(&mut self) -> ZResult<i32> {
        match self.next() {
            Some(TokenKind::Int(s)) => s
                .parse::<i32>()
                .map_err(|_| Status::invalid_argument("syntax error")),
            _ => Err(Status::invalid_argument("syntax error")),
        }
    }

    fn expect_keyword(&mut self, kw: Keyword) -> ZResult<()> {
        match self.next() {
            Some(TokenKind::Keyword(k)) if k == kw => Ok(()),
            _ => Err(Status::invalid_argument("syntax error")),
        }
    }

    fn consume_keyword(&mut self, kw: Keyword) -> bool {
        if matches!(self.peek(), Some(TokenKind::Keyword(k)) if k == kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect_symbol(&mut self, sym: Symbol) -> ZResult<()> {
        match self.next() {
            Some(TokenKind::Symbol(s)) if s == sym => Ok(()),
            _ => Err(Status::invalid_argument("syntax error")),
        }
    }

    fn consume_symbol(&mut self, sym: Symbol) -> bool {
        if matches!(self.peek(), Some(TokenKind::Symbol(s)) if s == sym) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sqlengine::parse_filter;

    #[test]
    fn test_parse_select_with_where_limit() {
        let q = SqlSelect::parse("SELECT * FROM t WHERE a = 1 AND b != 2 LIMIT 10").unwrap();
        assert_eq!(q.table, "t");
        assert_eq!(q.limit, Some(10));
        assert!(q.where_expr.is_some());
    }

    #[test]
    fn test_limit_accepts_signed_integers_like_reference_lexer() {
        let q = SqlSelect::parse("SELECT * FROM t LIMIT 0").unwrap();
        assert_eq!(q.limit, Some(0));

        let q = SqlSelect::parse("SELECT * FROM t LIMIT -1").unwrap();
        assert_eq!(q.limit, Some(-1));
    }

    #[test]
    fn test_compilation_unit_multiple_statements_returns_first_like_reference() {
        let q = SqlSelect::parse("SELECT * FROM t LIMIT 1; SELECT * FROM t LIMIT 2").unwrap();
        assert_eq!(q.limit, Some(1));
    }

    #[test]
    fn test_compilation_unit_multiple_statements_without_delimiter_is_accepted_like_reference() {
        let q = SqlSelect::parse("SELECT * FROM t LIMIT 1 SELECT * FROM t LIMIT 2").unwrap();
        assert_eq!(q.limit, Some(1));
    }

    #[test]
    fn test_split_vector_condition_requires_no_or_ancestor() {
        let q = SqlSelect::parse("SELECT * FROM t WHERE vec = [1,2] OR a = 1").unwrap();
        let err = q.where_expr.unwrap().split_vector_condition().unwrap_err();
        assert!(err.message.contains("OR ancestor"), "err={err:?}");
    }

    #[test]
    fn test_split_vector_condition_produces_scalar_filter_string_parseable_by_filter_parser() {
        let q = SqlSelect::parse("SELECT * FROM t WHERE vec = [1,2] AND (a = 1 OR b = 2)").unwrap();
        let (vc, scalar) = q.where_expr.unwrap().split_vector_condition().unwrap();
        assert!(vc.is_some());
        let s = scalar.unwrap().to_filter_string();
        // Ensure we can reuse the filter engine for the scalar remainder.
        parse_filter(s.as_str()).unwrap();
    }

    #[test]
    fn test_parse_single_row_matrix_vector_literal() {
        let q = SqlSelect::parse("SELECT * FROM t WHERE vec = [[1,2]] AND a = 1 LIMIT 10").unwrap();
        let (vc, scalar) = q.where_expr.unwrap().split_vector_condition().unwrap();
        let vc = vc.expect("expected vector condition");
        assert_eq!(vc.field, "vec");
        assert!(matches!(vc.literal, VectorLiteral::Matrix(rows) if rows == vec!["[1,2]".to_string()]));
        let s = scalar.unwrap().to_filter_string();
        parse_filter(s.as_str()).unwrap();
    }
}
