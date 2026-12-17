use super::pg_error;
use super::table::{Column, ColumnKind};
use finch_types::{CompareOp, Doc, Status, Value, ZResult};
use pgvector::Vector;
use postgres::types::ToSql;
use postgres::Row;

pub(super) type Param = Box<dyn ToSql + Sync>;

pub(super) fn column_type(column: &Column) -> String {
    match column.kind {
        ColumnKind::Text => "text".to_string(),
        ColumnKind::BigInt => "bigint".to_string(),
        ColumnKind::Real => "real".to_string(),
        ColumnKind::TextArray => "text[]".to_string(),
        ColumnKind::Vector => format!("vector({})", column.dimension),
    }
}

pub(super) struct WriteBatch<'a> {
    columns: &'a [Column],
    pub(super) indexes: Vec<Option<usize>>,
    pub(super) pks: Vec<String>,
    pub(super) cells: Vec<Vec<Cell>>,
}

pub(super) enum Cell {
    Text(Option<String>),
    BigInt(Option<i64>),
    Real(Option<f32>),
    Vector(Option<Vector>),
}

impl<'a> WriteBatch<'a> {
    pub(super) fn new(columns: &'a [Column]) -> Self {
        Self {
            columns,
            indexes: Vec::new(),
            pks: Vec::new(),
            cells: columns.iter().map(|_| Vec::new()).collect(),
        }
    }

    pub(super) fn push(&mut self, index: usize, doc: &Doc) -> Result<usize, Status> {
        let row = self
            .columns
            .iter()
            .map(|column| cell(column, doc.fields.get(&column.name)))
            .collect::<Result<Vec<_>, _>>()?;
        for (cells, cell) in self.cells.iter_mut().zip(row) {
            cells.push(cell);
        }
        self.indexes.push(Some(index));
        self.pks.push(doc.pk.clone());
        Ok(self.indexes.len() - 1)
    }

    pub(super) fn remove(&mut self, slot: usize) {
        self.indexes[slot] = None;
    }

    pub(super) fn finish(self) -> (Vec<usize>, Vec<Param>) {
        let keep = self.indexes.iter().map(Option::is_some).collect::<Vec<_>>();
        let mut params: Vec<Param> = vec![Box::new(kept(self.pks, &keep))];
        for (column, cells) in self.columns.iter().zip(self.cells) {
            let cells = kept(cells, &keep).into_iter();
            params.push(match column.kind {
                ColumnKind::BigInt => Box::new(
                    cells
                        .map(|c| match c {
                            Cell::BigInt(v) => v,
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
                ColumnKind::Real => Box::new(
                    cells
                        .map(|c| match c {
                            Cell::Real(v) => v,
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
                ColumnKind::Vector => Box::new(
                    cells
                        .map(|c| match c {
                            Cell::Vector(v) => v,
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
                ColumnKind::Text | ColumnKind::TextArray => Box::new(
                    cells
                        .map(|c| match c {
                            Cell::Text(v) => v,
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            });
        }
        (self.indexes.into_iter().flatten().collect(), params)
    }
}

pub(super) fn kept<T>(items: Vec<T>, keep: &[bool]) -> Vec<T> {
    items
        .into_iter()
        .zip(keep)
        .filter_map(|(item, keep)| keep.then_some(item))
        .collect()
}

pub(super) fn sorted(mut values: Vec<i64>) -> Vec<i64> {
    values.sort_unstable();
    values
}

pub(super) fn array_param_type(column: &Column) -> &'static str {
    match column.kind {
        ColumnKind::Text | ColumnKind::TextArray => "text[]",
        ColumnKind::BigInt => "bigint[]",
        ColumnKind::Real => "real[]",
        ColumnKind::Vector => "vector[]",
    }
}

pub(super) fn cell(column: &Column, value: Option<&Value>) -> Result<Cell, Status> {
    let value = value.filter(|value| !value.is_null());
    let mismatch =
        || Status::invalid_argument(format!("field {} does not hold {:?}", column.name, value));
    Ok(match column.kind {
        ColumnKind::Text => Cell::Text(
            value
                .map(|v| v.as_str().map(str::to_string).ok_or_else(mismatch))
                .transpose()?,
        ),
        ColumnKind::BigInt => {
            Cell::BigInt(value.map(|v| v.as_i64().ok_or_else(mismatch)).transpose()?)
        }
        ColumnKind::Real => Cell::Real(value.map(|v| v.as_f32().ok_or_else(mismatch)).transpose()?),
        ColumnKind::TextArray => Cell::Text(
            value
                .map(|v| match v {
                    Value::ArrayString(items) => {
                        serde_json::to_string(items).map_err(|e| Status::internal(e.to_string()))
                    }
                    _ => Err(mismatch()),
                })
                .transpose()?,
        ),
        ColumnKind::Vector => Cell::Vector(
            value
                .map(|v| match v {
                    Value::VecF32(items) if items.len() == column.dimension => {
                        Ok(Vector::from(items.clone()))
                    }
                    _ => Err(mismatch()),
                })
                .transpose()?,
        ),
    })
}

pub(super) fn scalar_param(column: &Column, value: &Value) -> ZResult<Param> {
    let mismatch = || {
        Status::invalid_argument(format!(
            "invalid filter: {:?} cannot compare with field {}",
            value, column.name
        ))
    };
    match (column.kind, value) {
        (ColumnKind::Text, Value::String(text)) => Ok(Box::new(text.clone())),
        (ColumnKind::BigInt, value) if value.as_i64().is_some() && !is_float(value) => {
            Ok(Box::new(value.as_i64().ok_or_else(mismatch)?))
        }
        (ColumnKind::BigInt | ColumnKind::Real, value) => {
            Ok(Box::new(as_f64(value).ok_or_else(mismatch)?))
        }
        _ => Err(mismatch()),
    }
}

pub(super) fn compared_column(column: &Column, value: &Value) -> String {
    let name = quote(&column.name);
    match column.kind {
        ColumnKind::Real => format!("{name}::float8"),
        ColumnKind::BigInt if is_float(value) => format!("{name}::float8"),
        _ => name,
    }
}

pub(super) fn list_param(column: &Column, values: &[Value]) -> ZResult<Param> {
    match column.kind {
        ColumnKind::Text => Ok(Box::new(string_list(values)?)),
        ColumnKind::BigInt => Ok(Box::new(
            values
                .iter()
                .map(|value| {
                    value.as_i64().ok_or_else(|| {
                        Status::invalid_argument(format!(
                            "invalid filter: {value:?} is not an integer for {}",
                            column.name
                        ))
                    })
                })
                .collect::<ZResult<Vec<i64>>>()?,
        )),
        _ => Err(Status::invalid_argument(format!(
            "invalid filter: IN is not supported on {}",
            column.name
        ))),
    }
}

pub(super) fn string_list(values: &[Value]) -> ZResult<Vec<String>> {
    values
        .iter()
        .map(|value| {
            value.as_str().map(str::to_string).ok_or_else(|| {
                Status::invalid_argument(format!("invalid filter: {value:?} is not a string"))
            })
        })
        .collect()
}

pub(super) fn is_float(value: &Value) -> bool {
    matches!(value, Value::F16(_) | Value::F32(_) | Value::F64(_))
}

pub(super) fn as_f64(value: &Value) -> Option<f64> {
    match value {
        Value::F64(v) => Some(*v),
        Value::I64(v) => Some(*v as f64),
        other => other.as_f32().map(f64::from),
    }
}

pub(super) fn compare_sql(op: &CompareOp) -> &'static str {
    match op {
        CompareOp::Equal => "=",
        CompareOp::NotEqual => "<>",
        CompareOp::LessThan => "<",
        CompareOp::LessEqual => "<=",
        CompareOp::GreaterThan => ">",
        CompareOp::GreaterEqual => ">=",
    }
}

pub(super) fn push_param(params: &mut Vec<Param>, param: Param) -> String {
    params.push(param);
    format!("${}", params.len())
}

pub(super) fn row_doc(row: &Row, columns: &[&Column], scored: bool) -> ZResult<Doc> {
    let mut doc = Doc::new(row.try_get::<_, String>(0).map_err(pg_error)?);
    for (i, column) in columns.iter().enumerate() {
        let index = i + 1;
        let value = match column.kind {
            ColumnKind::Text => row
                .try_get::<_, Option<String>>(index)
                .map(|v| v.map(Value::String)),
            ColumnKind::BigInt => row
                .try_get::<_, Option<i64>>(index)
                .map(|v| v.map(Value::I64)),
            ColumnKind::Real => row
                .try_get::<_, Option<f32>>(index)
                .map(|v| v.map(Value::F32)),
            ColumnKind::TextArray => row
                .try_get::<_, Option<Vec<String>>>(index)
                .map(|v| v.map(Value::ArrayString)),
            ColumnKind::Vector => row
                .try_get::<_, Option<Vector>>(index)
                .map(|v| v.map(|v| Value::VecF32(v.to_vec()))),
        }
        .map_err(pg_error)?;
        if let Some(value) = value {
            doc.fields.insert(column.name.clone(), value);
        }
    }
    if scored {
        doc.score = row.try_get::<_, f64>(columns.len() + 1).map_err(pg_error)? as f32;
    }
    Ok(doc)
}

pub(super) fn quote(identifier: &str) -> String {
    format!("\"{}\"", identifier.replace('"', "\"\""))
}
