use finch_types::{Status, ZResult};

use super::ast::*;
use super::lexer::*;

pub(super) struct Parser<'a> {
    input: &'a str,
    tokens: Vec<Token>,
    pos: usize,
}

impl<'a> Parser<'a> {
    pub(super) fn new(input: &'a str) -> Self {
        let tokens = Lexer::new(input).lex_all().unwrap_or_default();
        Parser {
            input,
            tokens,
            pos: 0,
        }
    }

    pub(super) fn parse_compilation_unit_first_select(mut self) -> ZResult<SqlSelect> {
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

        if self.pos < self.tokens.len() {
            return Err(Status::invalid_argument("syntax error"));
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
            // grammar: identifier IS NOT? NULL (function_call is not allowed here).
            if matches!(left, ValueExpr::FunctionCall { .. }) {
                return Err(Status::invalid_argument("syntax error"));
            }
            let negated = self.consume_keyword(Keyword::Not);
            self.expect_keyword(Keyword::Null)?;
            return Ok(RelExpr::IsNull {
                field: left,
                negated,
            });
        }

        // LIKE
        if self.consume_keyword(Keyword::Like) {
            // grammar: identifier LIKE value_expr (function_call is not allowed here).
            if matches!(left, ValueExpr::FunctionCall { .. }) {
                return Err(Status::invalid_argument("syntax error"));
            }
            let pat = self.parse_value_expr()?;
            return Ok(RelExpr::Like {
                field: left,
                pattern: pat,
            });
        }

        // NOT? IN (...)
        let negated = self.consume_keyword(Keyword::Not);
        if self.consume_keyword(Keyword::In) {
            // grammar: identifier NOT? IN (...) (function_call is not allowed here).
            if matches!(left, ValueExpr::FunctionCall { .. }) {
                return Err(Status::invalid_argument("syntax error"));
            }
            self.expect_symbol(Symbol::LParen)?;
            let values = self.parse_in_list_values()?;
            self.expect_symbol(Symbol::RParen)?;
            return Ok(RelExpr::InList {
                field: left,
                negated,
                values,
            });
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
            // grammar: identifier NOT? CONTAIN_* (...) (function_call is not allowed here).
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
            return Ok(RelExpr::Contain {
                field: left,
                op,
                negated,
                values,
            });
        }

        // Comparison operator
        let op = self.parse_cmp_op()?;
        let right = self.parse_value_expr()?;
        Ok(RelExpr::Compare {
            lhs: left,
            op,
            rhs: right,
        })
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
        // `regular_id` includes some keywords in identifier positions.
        // See SQLParser.g4 regular_id rule.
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
            TokenKind::Keyword(k) if Self::keyword_can_be_identifier(k) => Ok(self
                .input
                .get(tok.start..tok.end)
                .ok_or_else(|| Status::invalid_argument("syntax error"))?
                .to_string()),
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
