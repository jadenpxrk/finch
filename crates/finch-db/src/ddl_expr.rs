use arrow::array::{
    Array, Float32Array, Float64Array, Int32Array, Int64Array, UInt32Array, UInt64Array,
};
use arrow::datatypes::DataType as ArrowType;
use arrow::record_batch::RecordBatch;
use finch_types::{Status, ZResult};

#[derive(Debug, Clone)]
pub enum Expr {
    Number(f64),
    Column(String),
    Neg(Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone)]
enum Token {
    Ident(String),
    Number(f64),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
}

fn tokenize(s: &str) -> ZResult<Vec<Token>> {
    let mut out = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '+' => {
                out.push(Token::Plus);
                i += 1;
            }
            '-' => {
                out.push(Token::Minus);
                i += 1;
            }
            '*' => {
                out.push(Token::Star);
                i += 1;
            }
            '/' => {
                out.push(Token::Slash);
                i += 1;
            }
            '(' => {
                out.push(Token::LParen);
                i += 1;
            }
            ')' => {
                out.push(Token::RParen);
                i += 1;
            }
            '0'..='9' => {
                let start = i;
                i += 1;
                // Integer part.
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                // Fractional part.
                if i < chars.len() && chars[i] == '.' {
                    i += 1;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                // Optional exponent part: e[+/-]?\d+
                if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                    let exp_start = i;
                    i += 1;
                    if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
                        i += 1;
                    }
                    let digits_start = i;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                    if digits_start == i {
                        // Roll back: treat trailing `e` as invalid token boundary.
                        i = exp_start;
                    }
                }
                let text: String = chars[start..i].iter().collect();
                let v = text.parse::<f64>().map_err(|_| {
                    Status::invalid_argument(format!(
                        "invalid numeric literal in expression: '{}'",
                        text
                    ))
                })?;
                out.push(Token::Number(v));
            }
            _ => {
                if c.is_ascii_alphabetic() || c == '_' {
                    let start = i;
                    i += 1;
                    while i < chars.len() {
                        let c2 = chars[i];
                        // DDL arithmetic expression identifiers do not accept '-'.
                        if c2.is_ascii_alphanumeric() || c2 == '_' {
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    let ident: String = chars[start..i].iter().collect();
                    out.push(Token::Ident(ident));
                } else {
                    return Err(Status::invalid_argument(format!(
                        "invalid character in expression: '{}'",
                        c
                    )));
                }
            }
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(toks: Vec<Token>) -> Self {
        Parser { toks, pos: 0 }
    }

    fn peek(&self) -> Option<&Token> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn parse_expr(&mut self, min_bp: u8) -> ZResult<Expr> {
        let mut lhs = match self
            .next()
            .ok_or_else(|| Status::invalid_argument("empty expression"))?
        {
            Token::Number(v) => Expr::Number(v),
            Token::Ident(s) => Expr::Column(s),
            Token::Plus => {
                // unary plus is allowed.
                let rhs = self.parse_expr(10)?;
                rhs
            }
            Token::Minus => {
                let rhs = self.parse_expr(10)?;
                Expr::Neg(Box::new(rhs))
            }
            Token::LParen => {
                let e = self.parse_expr(0)?;
                match self.next() {
                    Some(Token::RParen) => e,
                    _ => return Err(Status::invalid_argument("missing ')' in expression")),
                }
            }
            other => {
                return Err(Status::invalid_argument(format!(
                    "unexpected token in expression: {:?}",
                    other
                )));
            }
        };

        loop {
            #[derive(Clone, Copy)]
            enum OpKind {
                Add,
                Sub,
                Mul,
                Div,
            }

            let op = match self.peek() {
                Some(Token::Plus) => (1u8, 2u8, OpKind::Add),
                Some(Token::Minus) => (1u8, 2u8, OpKind::Sub),
                Some(Token::Star) => (3u8, 4u8, OpKind::Mul),
                Some(Token::Slash) => (3u8, 4u8, OpKind::Div),
                _ => break,
            };
            let (l_bp, r_bp, _tok) = op;
            if l_bp < min_bp {
                break;
            }
            let _ = self.next();
            let rhs = self.parse_expr(r_bp)?;
            lhs = match op.2 {
                OpKind::Add => Expr::Add(Box::new(lhs), Box::new(rhs)),
                OpKind::Sub => Expr::Sub(Box::new(lhs), Box::new(rhs)),
                OpKind::Mul => Expr::Mul(Box::new(lhs), Box::new(rhs)),
                OpKind::Div => Expr::Div(Box::new(lhs), Box::new(rhs)),
            };
        }

        Ok(lhs)
    }
}

pub fn parse_expression(s: &str) -> ZResult<Expr> {
    let toks = tokenize(s)?;
    let mut p = Parser::new(toks);
    let e = p.parse_expr(0)?;
    if p.peek().is_some() {
        return Err(Status::invalid_argument(
            "unexpected trailing tokens in expression",
        ));
    }
    Ok(e)
}

#[derive(Debug, Clone)]
pub enum BoundExpr {
    Number(f64),
    Column { index: usize, dtype: ArrowType },
    Neg(Box<BoundExpr>),
    Add(Box<BoundExpr>, Box<BoundExpr>),
    Sub(Box<BoundExpr>, Box<BoundExpr>),
    Mul(Box<BoundExpr>, Box<BoundExpr>),
    Div(Box<BoundExpr>, Box<BoundExpr>),
}

pub fn bind_expression(expr: &Expr, batch: &RecordBatch) -> ZResult<BoundExpr> {
    let schema = batch.schema();
    fn bind_inner(
        expr: &Expr,
        schema: &arrow::datatypes::Schema,
        batch: &RecordBatch,
    ) -> ZResult<BoundExpr> {
        Ok(match expr {
            Expr::Number(v) => BoundExpr::Number(*v),
            Expr::Column(name) => {
                let idx = schema.index_of(name).map_err(|_| {
                    Status::invalid_argument(format!(
                        "expression references unknown column '{}'",
                        name
                    ))
                })?;
                let col = batch.column(idx);
                let dtype = col.data_type().clone();
                match dtype {
                    ArrowType::Int32
                    | ArrowType::Int64
                    | ArrowType::UInt32
                    | ArrowType::UInt64
                    | ArrowType::Float32
                    | ArrowType::Float64 => {}
                    _ => {
                        return Err(Status::invalid_argument(format!(
                            "expression references non-numeric column '{}'",
                            name
                        )));
                    }
                }
                BoundExpr::Column { index: idx, dtype }
            }
            Expr::Neg(a) => BoundExpr::Neg(Box::new(bind_inner(a, schema, batch)?)),
            Expr::Add(a, b) => BoundExpr::Add(
                Box::new(bind_inner(a, schema, batch)?),
                Box::new(bind_inner(b, schema, batch)?),
            ),
            Expr::Sub(a, b) => BoundExpr::Sub(
                Box::new(bind_inner(a, schema, batch)?),
                Box::new(bind_inner(b, schema, batch)?),
            ),
            Expr::Mul(a, b) => BoundExpr::Mul(
                Box::new(bind_inner(a, schema, batch)?),
                Box::new(bind_inner(b, schema, batch)?),
            ),
            Expr::Div(a, b) => BoundExpr::Div(
                Box::new(bind_inner(a, schema, batch)?),
                Box::new(bind_inner(b, schema, batch)?),
            ),
        })
    }
    bind_inner(expr, schema.as_ref(), batch)
}

fn numeric_value(col: &dyn Array, row: usize, dtype: &ArrowType) -> Option<f64> {
    if col.is_null(row) {
        return None;
    }
    match dtype {
        ArrowType::Int32 => col
            .as_any()
            .downcast_ref::<Int32Array>()
            .map(|a| a.value(row) as f64),
        ArrowType::Int64 => col
            .as_any()
            .downcast_ref::<Int64Array>()
            .map(|a| a.value(row) as f64),
        ArrowType::UInt32 => col
            .as_any()
            .downcast_ref::<UInt32Array>()
            .map(|a| a.value(row) as f64),
        ArrowType::UInt64 => col
            .as_any()
            .downcast_ref::<UInt64Array>()
            .map(|a| a.value(row) as f64),
        ArrowType::Float32 => col
            .as_any()
            .downcast_ref::<Float32Array>()
            .map(|a| a.value(row) as f64),
        ArrowType::Float64 => col
            .as_any()
            .downcast_ref::<Float64Array>()
            .map(|a| a.value(row)),
        _ => None,
    }
}

impl BoundExpr {
    pub fn eval(&self, batch: &RecordBatch, row: usize) -> Option<f64> {
        match self {
            BoundExpr::Number(v) => Some(*v),
            BoundExpr::Column { index, dtype } => {
                let col = batch.column(*index);
                numeric_value(col.as_ref(), row, dtype)
            }
            BoundExpr::Neg(a) => a.eval(batch, row).map(|v| -v),
            BoundExpr::Add(a, b) => match (a.eval(batch, row), b.eval(batch, row)) {
                (Some(x), Some(y)) => Some(x + y),
                _ => None,
            },
            BoundExpr::Sub(a, b) => match (a.eval(batch, row), b.eval(batch, row)) {
                (Some(x), Some(y)) => Some(x - y),
                _ => None,
            },
            BoundExpr::Mul(a, b) => match (a.eval(batch, row), b.eval(batch, row)) {
                (Some(x), Some(y)) => Some(x * y),
                _ => None,
            },
            BoundExpr::Div(a, b) => match (a.eval(batch, row), b.eval(batch, row)) {
                (Some(_), Some(y)) if y == 0.0 => None,
                (Some(x), Some(y)) => Some(x / y),
                _ => None,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_expression_accepts_no_whitespace_arithmetic_like_reference() {
        let e = parse_expression("1+2*3").unwrap();
        // Just ensure it parsed; evaluation correctness is covered via collection integration tests.
        assert!(matches!(e, Expr::Add(_, _)));
    }

    #[test]
    fn test_parse_expression_accepts_unary_plus_like_reference() {
        let e = parse_expression("+123").unwrap();
        assert!(matches!(e, Expr::Number(v) if (v - 123.0).abs() < 1e-12));
    }

    #[test]
    fn test_parse_expression_rejects_leading_dot_number_like_reference() {
        let err = parse_expression(".5").unwrap_err();
        assert!(
            err.message.contains("invalid character")
                || err.message.contains("invalid numeric literal")
        );
    }

    #[test]
    fn test_parse_expression_scientific_notation_roundtrips() {
        let e = parse_expression("1e-3+2").unwrap();
        assert!(matches!(e, Expr::Add(_, _)));
    }
}
