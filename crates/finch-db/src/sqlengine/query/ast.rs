use finch_types::{Status, ZResult};

use super::parser::Parser;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlSelect {
    pub table: String,
    pub selected: Vec<SelectItem>,
    pub where_expr: Option<LogicExpr>,
    pub order_by: Vec<OrderByItem>,
    /// LIMIT accepts a signed integer; values <= 0 behave as "unset"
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
    /// a vector condition must not have an `OR` ancestor.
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
                        return Err(Status::invalid_argument(
                            "vector condition must NOT be OR ancestor.",
                        ));
                    }
                    Ok((None, Some(LogicExpr::Or(a, b))))
                }
                LogicExpr::And(a, b) => {
                    let (va, ra) = remove(*a)?;
                    let (vb, rb) = remove(*b)?;
                    if va.is_some() && vb.is_some() {
                        return Err(Status::invalid_argument(
                            "only one vector condition is supported",
                        ));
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
            RelExpr::Compare {
                lhs,
                op: CmpOp::Eq,
                rhs,
            } => {
                let ValueExpr::Ident(field) = lhs else {
                    return None;
                };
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
            RelExpr::Compare { lhs, op, rhs } => format!(
                "{} {} {}",
                lhs.to_filter_string(),
                op.to_filter_string(),
                rhs.to_filter_string()
            ),
            RelExpr::Like { field, pattern } => format!(
                "{} LIKE {}",
                field.to_filter_string(),
                pattern.to_filter_string()
            ),
            RelExpr::InList {
                field,
                negated,
                values,
            } => {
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
            RelExpr::Contain {
                field,
                op,
                negated,
                values,
            } => {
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
                if *b {
                    "true".to_string()
                } else {
                    "false".to_string()
                }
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
