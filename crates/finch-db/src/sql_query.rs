use std::cmp::Ordering;
use std::collections::HashSet;
use std::sync::Arc;

use finch_types::{
    CollectionSchema, DataType, Doc, Status, Value, VectorQuery, ZResult, SYS_GLOBAL_DOC_ID,
    SYS_LOCAL_ROW_ID, SYS_SCORE, SYS_USER_ID,
};

use crate::row_locator::RowLocator;
use crate::sqlengine::query::{
    CmpOp, LogicExpr, RelExpr, SelectItem as SqlSelectItem, SqlSelect, ValueExpr, VectorCond,
    VectorLiteral as SqlVectorLiteral,
};
use crate::system_projection::SystemColumnOutputs;
use crate::vector_literal::{
    parse_vector_literal_f32, parse_vector_literal_u32, parse_vector_literal_u64,
};

const DEFAULT_SQL_TOPN: usize = 20;

pub(crate) struct SqlQueryPlan {
    query: VectorQuery,
    projection: SqlProjection,
}

impl SqlQueryPlan {
    pub(crate) fn prepare(sql: &str, schema: &CollectionSchema) -> ZResult<Self> {
        let select = SqlSelect::parse(sql)?;

        if select.table != schema.name {
            return Err(Status::invalid_argument(format!(
                "table not found: {}",
                select.table
            )));
        }

        let topk = match select.limit {
            Some(n) if n > 0 => n as usize,
            _ => DEFAULT_SQL_TOPN,
        };

        let (vector_cond, scalar_expr) = match select.where_expr.clone() {
            None => (None, None),
            Some(expr) => split_vector_condition_with_schema(expr, schema)?,
        };
        let filter = scalar_expr
            .as_ref()
            .map(|e| e.to_filter_string())
            .and_then(|s| {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            });

        let (order_by, order_by_scalar_fetch, needs_row_id_base, needs_doc_id_for_order_by) =
            prepare_order_by(schema, &select)?;

        let projection = SqlProjection::prepare(
            schema,
            &select,
            order_by,
            order_by_scalar_fetch,
            needs_row_id_base,
            needs_doc_id_for_order_by,
        )?;

        let mut query = VectorQuery {
            topk,
            field_name: String::new(),
            id: None,
            query_vector: Vec::new(),
            query_vector_u32: Vec::new(),
            query_vector_u64: Vec::new(),
            sparse_indices: Vec::new(),
            sparse_values: Vec::new(),
            filter,
            include_vector: projection.include_vector,
            include_doc_id: projection.include_doc_id,
            output_fields: projection.output_fields.clone(),
            query_params: finch_types::QueryParams::default(),
        };

        apply_vector_condition(schema, vector_cond, &mut query)?;

        Ok(Self { query, projection })
    }

    pub(crate) fn into_parts(self) -> (VectorQuery, SqlProjection) {
        (self.query, self.projection)
    }
}

pub(crate) struct SqlProjection {
    include_vector: bool,
    include_doc_id: bool,
    output_fields: Option<Vec<String>>,
    saw_asterisk: bool,
    scalar_sources: Vec<String>,
    vector_sources: Vec<String>,
    scalar_selects: Vec<(String, String)>,
    vector_selects: Vec<(String, String)>,
    scalar_keep_sources: HashSet<String>,
    vector_keep_sources: HashSet<String>,
    system_outputs: SystemColumnOutputs,
    expose_doc_id_member: bool,
    order_by: Vec<(OrderByField, bool)>,
}

impl SqlProjection {
    fn prepare(
        schema: &CollectionSchema,
        select: &SqlSelect,
        order_by: Vec<(OrderByField, bool)>,
        order_by_scalar_fetch: Vec<String>,
        needs_row_id_base: bool,
        needs_doc_id_for_order_by: bool,
    ) -> ZResult<Self> {
        let mut saw_asterisk = false;
        let mut scalar_sources: Vec<String> = Vec::new();
        let mut vector_sources: Vec<String> = Vec::new();
        let mut scalar_selects: Vec<(String, String)> = Vec::new();
        let mut vector_selects: Vec<(String, String)> = Vec::new();
        let mut scalar_keep_sources: HashSet<String> = HashSet::new();
        let mut vector_keep_sources: HashSet<String> = HashSet::new();

        let mut uid_outputs: Vec<String> = Vec::new();
        let mut row_id_outputs: Vec<String> = Vec::new();
        let mut global_doc_id_outputs: Vec<String> = Vec::new();
        let mut score_outputs: Vec<String> = Vec::new();

        for item in &select.selected {
            match item {
                SqlSelectItem::Asterisk => {
                    saw_asterisk = true;
                }
                SqlSelectItem::Field { name, alias } => {
                    let out_name = alias.clone().unwrap_or_else(|| name.clone());
                    match name.as_str() {
                        SYS_USER_ID => uid_outputs.push(out_name),
                        SYS_LOCAL_ROW_ID => row_id_outputs.push(out_name),
                        SYS_GLOBAL_DOC_ID => global_doc_id_outputs.push(out_name),
                        SYS_SCORE => score_outputs.push(out_name),
                        _ => {
                            let fs = schema.get_field(name).ok_or_else(|| {
                                Status::invalid_argument(format!("{name} not defined in schema"))
                            })?;
                            if fs.data_type.is_vector() {
                                vector_sources.push(name.clone());
                                vector_selects.push((name.clone(), out_name.clone()));
                                if out_name == *name {
                                    vector_keep_sources.insert(name.clone());
                                }
                            } else {
                                scalar_sources.push(name.clone());
                                scalar_selects.push((name.clone(), out_name.clone()));
                                if out_name == *name {
                                    scalar_keep_sources.insert(name.clone());
                                }
                            }
                        }
                    }
                }
            }
        }

        scalar_sources.sort();
        scalar_sources.dedup();
        vector_sources.sort();
        vector_sources.dedup();

        for field in &order_by_scalar_fetch {
            if !scalar_sources.iter().any(|source| source == field) {
                scalar_sources.push(field.clone());
            }
        }
        scalar_sources.sort();
        scalar_sources.dedup();

        let include_vector = !vector_sources.is_empty();
        let system_outputs = SystemColumnOutputs::new(
            uid_outputs,
            row_id_outputs,
            global_doc_id_outputs,
            score_outputs,
        );
        let expose_doc_id_member = system_outputs.wants_global_doc_id();
        let include_doc_id = expose_doc_id_member
            || system_outputs.wants_row_id()
            || needs_row_id_base
            || needs_doc_id_for_order_by;

        let output_fields = if saw_asterisk {
            None
        } else if scalar_sources.is_empty() {
            Some(Vec::new())
        } else {
            Some(scalar_sources.clone())
        };

        Ok(Self {
            include_vector,
            include_doc_id,
            output_fields,
            saw_asterisk,
            scalar_sources,
            vector_sources,
            scalar_selects,
            vector_selects,
            scalar_keep_sources,
            vector_keep_sources,
            system_outputs,
            expose_doc_id_member,
            order_by,
        })
    }

    pub(crate) fn needs_projection(&self) -> bool {
        self.include_vector
            || self.system_outputs.wants_any()
            || !self.order_by.is_empty()
            || self
                .scalar_selects
                .iter()
                .any(|(source, out)| source != out)
            || self
                .vector_selects
                .iter()
                .any(|(source, out)| source != out)
    }

    pub(crate) fn apply(
        self,
        mut docs: Vec<Arc<Doc>>,
        row_locator: &RowLocator,
    ) -> ZResult<Vec<Arc<Doc>>> {
        if !self.needs_projection() {
            return Ok(docs);
        }

        let vector_source_set: HashSet<&str> =
            self.vector_sources.iter().map(String::as_str).collect();

        let mut out: Vec<(Vec<OrderKey>, Arc<Doc>)> = Vec::with_capacity(docs.len());
        for doc in docs.drain(..) {
            let mut doc = (*doc).clone();
            let order_keys = self.order_keys_for_doc(&doc, row_locator)?;

            if self.include_vector {
                doc.fields.retain(|key, value| {
                    !value.is_vector() || vector_source_set.contains(key.as_str())
                });
                for (source, out_name) in &self.vector_selects {
                    if let Some(value) = doc.fields.get(source).cloned() {
                        doc.fields.insert(out_name.clone(), value);
                    }
                }
                for source in &self.vector_sources {
                    if !self.vector_keep_sources.contains(source) {
                        doc.fields.remove(source);
                    }
                }
            }

            for (source, out_name) in &self.scalar_selects {
                if let Some(value) = doc.fields.get(source).cloned() {
                    doc.fields.insert(out_name.clone(), value);
                }
            }
            if !self.saw_asterisk {
                for source in &self.scalar_sources {
                    if !self.scalar_keep_sources.contains(source) {
                        doc.fields.remove(source);
                    }
                }
            }

            self.system_outputs
                .insert_into_doc(&mut doc, Some(row_locator))?;

            if !self.expose_doc_id_member {
                doc.doc_id = 0;
            }

            out.push((order_keys, Arc::new(doc)));
        }

        if !self.order_by.is_empty() {
            out.sort_by(|(left_keys, left_doc), (right_keys, right_doc)| {
                for (idx, (_field, desc)) in self.order_by.iter().enumerate() {
                    let left = left_keys.get(idx).unwrap_or(&OrderKey::Null);
                    let right = right_keys.get(idx).unwrap_or(&OrderKey::Null);
                    let ord = cmp_order_key(left, right, *desc);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                left_doc.pk.cmp(&right_doc.pk)
            });
        }

        Ok(out.into_iter().map(|(_, doc)| doc).collect())
    }

    fn order_keys_for_doc(&self, doc: &Doc, row_locator: &RowLocator) -> ZResult<Vec<OrderKey>> {
        if self.order_by.is_empty() {
            return Ok(Vec::new());
        }

        let mut keys = Vec::with_capacity(self.order_by.len());
        for (field, _desc) in &self.order_by {
            let key = match field {
                OrderByField::System(sys) => match sys {
                    OrderBySystem::Uid => OrderKey::String(doc.pk.clone()),
                    OrderBySystem::GlobalDocId => OrderKey::U64(doc.doc_id),
                    OrderBySystem::Score => OrderKey::F64(doc.score as f64),
                    OrderBySystem::RowId => {
                        let row_id = row_locator.row_id(doc.doc_id).ok_or_else(|| {
                            Status::internal(format!(
                                "failed to resolve segment for doc_id={}",
                                doc.doc_id
                            ))
                        })?;
                        OrderKey::U64(row_id)
                    }
                },
                OrderByField::Scalar { name, dt } => scalar_order_key(doc.fields.get(name), *dt),
            };
            keys.push(key);
        }
        Ok(keys)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OrderBySystem {
    Uid,
    RowId,
    GlobalDocId,
    Score,
}

#[derive(Clone, Debug)]
enum OrderByField {
    System(OrderBySystem),
    Scalar { name: String, dt: DataType },
}

#[derive(Clone, Debug)]
enum OrderKey {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    String(String),
    Bytes(Vec<u8>),
}

fn prepare_order_by(
    schema: &CollectionSchema,
    select: &SqlSelect,
) -> ZResult<(Vec<(OrderByField, bool)>, Vec<String>, bool, bool)> {
    let mut order_by: Vec<(OrderByField, bool)> = Vec::new();
    let mut order_by_scalar_fetch: Vec<String> = Vec::new();
    let mut needs_row_id_base = false;
    let mut needs_doc_id_for_order_by = false;

    for item in &select.order_by {
        let field = item.field.as_str();
        let (order_field, scalar_fetch) = match field {
            SYS_USER_ID => (OrderByField::System(OrderBySystem::Uid), None),
            SYS_LOCAL_ROW_ID => {
                needs_row_id_base = true;
                needs_doc_id_for_order_by = true;
                (OrderByField::System(OrderBySystem::RowId), None)
            }
            SYS_GLOBAL_DOC_ID => {
                needs_doc_id_for_order_by = true;
                (OrderByField::System(OrderBySystem::GlobalDocId), None)
            }
            SYS_SCORE => (OrderByField::System(OrderBySystem::Score), None),
            _ => {
                let fs = schema.get_field(field).ok_or_else(|| {
                    Status::invalid_argument(format!("{field} not defined in schema"))
                })?;
                if fs.data_type.is_vector() {
                    return Err(Status::invalid_argument(format!(
                        "{field} not defined in schema"
                    )));
                }
                if fs.data_type.is_array() {
                    return Err(Status::invalid_argument(
                        "order by fields should not be array data type",
                    ));
                }
                (
                    OrderByField::Scalar {
                        name: field.to_string(),
                        dt: fs.data_type,
                    },
                    Some(field.to_string()),
                )
            }
        };
        if let Some(field) = scalar_fetch {
            order_by_scalar_fetch.push(field);
        }
        order_by.push((order_field, item.desc));
    }

    order_by_scalar_fetch.sort();
    order_by_scalar_fetch.dedup();

    Ok((
        order_by,
        order_by_scalar_fetch,
        needs_row_id_base,
        needs_doc_id_for_order_by,
    ))
}

fn apply_vector_condition(
    schema: &CollectionSchema,
    vector_cond: Option<VectorCond>,
    query: &mut VectorQuery,
) -> ZResult<()> {
    let Some(vector_cond) = vector_cond else {
        return Ok(());
    };

    let vector_fs = schema
        .get_field(vector_cond.field.as_str())
        .ok_or_else(|| {
            Status::invalid_argument(format!("vector field not found: {}", vector_cond.field))
        })?;
    if !vector_fs.data_type.is_vector() {
        return Err(Status::invalid_argument(format!(
            "vector field not found: {}",
            vector_cond.field
        )));
    }

    query.field_name = vector_cond.field;
    match vector_cond.literal {
        SqlVectorLiteral::Vector(vector) => {
            apply_vector_literal(vector_fs.data_type, vector.as_str(), query)
        }
        SqlVectorLiteral::Matrix(rows) => {
            apply_matrix_vector_literal(vector_fs.data_type, &rows, query)
        }
    }
}

fn apply_vector_literal(
    data_type: DataType,
    literal: &str,
    query: &mut VectorQuery,
) -> ZResult<()> {
    match data_type {
        DataType::VectorBinary32 => {
            query.query_vector_u32 = parse_vector_literal_u32(literal)?;
        }
        DataType::VectorBinary64 => {
            query.query_vector_u64 = parse_vector_literal_u64(literal)?;
        }
        dt if dt.is_sparse() => {
            let values = parse_vector_literal_f32(literal)?;
            query.sparse_indices = (0..values.len() as u32).collect();
            query.sparse_values = values;
        }
        _ => {
            query.query_vector = parse_vector_literal_f32(literal)?;
        }
    }
    Ok(())
}

fn apply_matrix_vector_literal(
    data_type: DataType,
    rows: &[String],
    query: &mut VectorQuery,
) -> ZResult<()> {
    match data_type {
        DataType::VectorBinary32 => {
            let mut values = Vec::new();
            for row in rows {
                values.extend(parse_vector_literal_u32(row.as_str())?);
            }
            query.query_vector_u32 = values;
        }
        DataType::VectorBinary64 => {
            let mut values = Vec::new();
            for row in rows {
                values.extend(parse_vector_literal_u64(row.as_str())?);
            }
            query.query_vector_u64 = values;
        }
        dt if dt.is_sparse() => {
            let mut values = Vec::new();
            for row in rows {
                values.extend(parse_vector_literal_f32(row.as_str())?);
            }
            query.sparse_indices = (0..values.len() as u32).collect();
            query.sparse_values = values;
        }
        _ => {
            let mut values = Vec::new();
            for row in rows {
                values.extend(parse_vector_literal_f32(row.as_str())?);
            }
            query.query_vector = values;
        }
    }
    Ok(())
}

fn split_vector_condition_with_schema(
    expr: LogicExpr,
    schema: &CollectionSchema,
) -> ZResult<(Option<VectorCond>, Option<LogicExpr>)> {
    let mut first_vector_text: Option<String> = None;
    remove_vector_condition(expr, schema, false, &mut first_vector_text)
}

fn remove_vector_condition(
    expr: LogicExpr,
    schema: &CollectionSchema,
    or_ancestor: bool,
    first_vector_text: &mut Option<String>,
) -> ZResult<(Option<VectorCond>, Option<LogicExpr>)> {
    match expr {
        LogicExpr::Or(left, right) => {
            let (left_vector, left_remaining) =
                remove_vector_condition(*left, schema, true, first_vector_text)?;
            let (right_vector, right_remaining) =
                remove_vector_condition(*right, schema, true, first_vector_text)?;

            if left_vector.is_some() || right_vector.is_some() {
                return Err(Status::invalid_argument(
                    "vector condition must NOT be OR ancestor.",
                ));
            }

            let remaining = match (left_remaining, right_remaining) {
                (None, None) => None,
                (Some(expr), None) | (None, Some(expr)) => Some(expr),
                (Some(left), Some(right)) => Some(LogicExpr::Or(Box::new(left), Box::new(right))),
            };
            Ok((None, remaining))
        }
        LogicExpr::And(left, right) => {
            let (left_vector, left_remaining) =
                remove_vector_condition(*left, schema, or_ancestor, first_vector_text)?;
            let (right_vector, right_remaining) =
                remove_vector_condition(*right, schema, or_ancestor, first_vector_text)?;

            if let (Some(first), Some(second)) = (left_vector.as_ref(), right_vector.as_ref()) {
                return Err(invalid_more_than_one_vector(
                    first_vector_text.as_deref().unwrap_or(first.field.as_str()),
                    second.field.as_str(),
                ));
            }

            let vector = left_vector.or(right_vector);
            let remaining = match (left_remaining, right_remaining) {
                (None, None) => None,
                (Some(expr), None) | (None, Some(expr)) => Some(expr),
                (Some(left), Some(right)) => Some(LogicExpr::And(Box::new(left), Box::new(right))),
            };
            Ok((vector, remaining))
        }
        LogicExpr::Rel(rel) => remove_vector_relation(rel, schema, or_ancestor, first_vector_text),
    }
}

fn remove_vector_relation(
    rel: RelExpr,
    schema: &CollectionSchema,
    or_ancestor: bool,
    first_vector_text: &mut Option<String>,
) -> ZResult<(Option<VectorCond>, Option<LogicExpr>)> {
    let rel_text = rel.to_filter_string();
    match &rel {
        RelExpr::Compare { lhs, op, rhs } => {
            if let ValueExpr::Ident(field) = lhs {
                if field_is_vector(schema, field.as_str()) {
                    if or_ancestor {
                        return Err(Status::invalid_argument(
                            "vector condition must NOT be OR ancestor.",
                        ));
                    }
                    if *op != CmpOp::Eq {
                        return Err(Status::invalid_argument(format!(
                            "vector field only support EQ. {}",
                            rel_text
                        )));
                    }
                    return vector_compare_condition(field, rhs, rel_text, first_vector_text);
                }

                if is_vector_lit(rhs) {
                    if field_exists(schema, field.as_str()) {
                        return Err(Status::invalid_argument(format!(
                            "field type and value type not match in relation expr. {}",
                            rel_text
                        )));
                    }
                    return Err(Status::invalid_argument(format!(
                        "vector vector not supported for schema free field in relation expr: {}",
                        rel_text
                    )));
                }
            } else if is_vector_lit(rhs) {
                return Err(Status::invalid_argument(format!(
                    "left side in relation expr must be single field name or function call. {}",
                    rel_text
                )));
            }
        }
        RelExpr::Like { field, pattern } => {
            if is_vector_lit(pattern) {
                return Err(Status::invalid_argument(
                    "like phrase only support string now.",
                ));
            }
            reject_vector_non_eq_relation(schema, field, or_ancestor, &rel_text)?;
        }
        RelExpr::InList { field, .. }
        | RelExpr::Contain { field, .. }
        | RelExpr::IsNull { field, .. } => {
            reject_vector_non_eq_relation(schema, field, or_ancestor, &rel_text)?;
        }
    }

    Ok((None, Some(LogicExpr::Rel(rel))))
}

fn vector_compare_condition(
    field: &str,
    rhs: &ValueExpr,
    rel_text: String,
    first_vector_text: &mut Option<String>,
) -> ZResult<(Option<VectorCond>, Option<LogicExpr>)> {
    match rhs {
        ValueExpr::VectorLiteral(vector) => {
            first_vector_text.get_or_insert_with(|| rel_text.clone());
            Ok((
                Some(VectorCond {
                    field: field.to_string(),
                    literal: SqlVectorLiteral::Vector(vector.clone()),
                }),
                None,
            ))
        }
        ValueExpr::MatrixLiteral(rows) => {
            first_vector_text.get_or_insert_with(|| rel_text.clone());
            Ok((
                Some(VectorCond {
                    field: field.to_string(),
                    literal: SqlVectorLiteral::Matrix(rows.clone()),
                }),
                None,
            ))
        }
        _ => Err(Status::invalid_argument("invalid vector value node.")),
    }
}

fn reject_vector_non_eq_relation(
    schema: &CollectionSchema,
    field: &ValueExpr,
    or_ancestor: bool,
    rel_text: &str,
) -> ZResult<()> {
    if let ValueExpr::Ident(name) = field {
        if field_is_vector(schema, name.as_str()) {
            if or_ancestor {
                return Err(Status::invalid_argument(
                    "vector condition must NOT be OR ancestor.",
                ));
            }
            return Err(Status::invalid_argument(format!(
                "vector field only support EQ. {}",
                rel_text
            )));
        }
    }
    Ok(())
}

fn field_is_vector(schema: &CollectionSchema, field: &str) -> bool {
    schema
        .get_field(field)
        .is_some_and(|field_schema| field_schema.data_type.is_vector())
}

fn field_exists(schema: &CollectionSchema, field: &str) -> bool {
    schema.get_field(field).is_some()
}

fn is_vector_lit(value: &ValueExpr) -> bool {
    matches!(
        value,
        ValueExpr::VectorLiteral(_) | ValueExpr::MatrixLiteral(_)
    )
}

fn invalid_more_than_one_vector(first: &str, second: &str) -> Status {
    Status::invalid_argument(format!(
        "more than one vector search is not supported. {first} {second}"
    ))
}

fn scalar_order_key(value: Option<&Value>, data_type: DataType) -> OrderKey {
    let Some(value) = value else {
        return OrderKey::Null;
    };
    if value.is_null() {
        return OrderKey::Null;
    }

    match data_type {
        DataType::Bool => match value {
            Value::Bool(x) => OrderKey::Bool(*x),
            _ => OrderKey::Null,
        },
        DataType::Int8 => match value {
            Value::I8(x) => OrderKey::I64(*x as i64),
            _ => OrderKey::Null,
        },
        DataType::Int16 => match value {
            Value::I16(x) => OrderKey::I64(*x as i64),
            _ => OrderKey::Null,
        },
        DataType::Int32 => match value {
            Value::I32(x) => OrderKey::I64(*x as i64),
            _ => OrderKey::Null,
        },
        DataType::Int64 => match value {
            Value::I64(x) => OrderKey::I64(*x),
            _ => OrderKey::Null,
        },
        DataType::Uint8 => match value {
            Value::U8(x) => OrderKey::U64(*x as u64),
            _ => OrderKey::Null,
        },
        DataType::Uint16 => match value {
            Value::U16(x) => OrderKey::U64(*x as u64),
            _ => OrderKey::Null,
        },
        DataType::Uint32 => match value {
            Value::U32(x) => OrderKey::U64(*x as u64),
            _ => OrderKey::Null,
        },
        DataType::Uint64 => match value {
            Value::U64(x) => OrderKey::U64(*x),
            _ => OrderKey::Null,
        },
        DataType::Float16 => match value {
            Value::F16(x) => OrderKey::F64(x.to_f32() as f64),
            _ => OrderKey::Null,
        },
        DataType::Float32 => match value {
            Value::F32(x) => OrderKey::F64(*x as f64),
            _ => OrderKey::Null,
        },
        DataType::Float64 => match value {
            Value::F64(x) => OrderKey::F64(*x),
            _ => OrderKey::Null,
        },
        DataType::String => match value {
            Value::String(s) => OrderKey::String(s.clone()),
            _ => OrderKey::Null,
        },
        DataType::Bytes | DataType::Binary => match value {
            Value::Bytes(bytes) => OrderKey::Bytes(bytes.clone()),
            _ => OrderKey::Null,
        },
        _ => OrderKey::Null,
    }
}

fn cmp_order_key(left: &OrderKey, right: &OrderKey, desc: bool) -> Ordering {
    let left_null = matches!(left, OrderKey::Null);
    let right_null = matches!(right, OrderKey::Null);
    if left_null && right_null {
        return Ordering::Equal;
    }
    if left_null {
        return Ordering::Greater;
    }
    if right_null {
        return Ordering::Less;
    }

    let ord = match (left, right) {
        (OrderKey::Bool(x), OrderKey::Bool(y)) => x.cmp(y),
        (OrderKey::I64(x), OrderKey::I64(y)) => x.cmp(y),
        (OrderKey::U64(x), OrderKey::U64(y)) => x.cmp(y),
        (OrderKey::F64(x), OrderKey::F64(y)) => x.partial_cmp(y).unwrap_or_else(|| {
            if x.is_nan() && y.is_nan() {
                Ordering::Equal
            } else if x.is_nan() {
                Ordering::Greater
            } else {
                Ordering::Less
            }
        }),
        (OrderKey::String(x), OrderKey::String(y)) => x.cmp(y),
        (OrderKey::Bytes(x), OrderKey::Bytes(y)) => x.cmp(y),
        _ => order_key_rank(left).cmp(&order_key_rank(right)),
    };

    if desc {
        ord.reverse()
    } else {
        ord
    }
}

fn order_key_rank(key: &OrderKey) -> u8 {
    match key {
        OrderKey::Null => 0,
        OrderKey::Bool(_) => 1,
        OrderKey::I64(_) => 2,
        OrderKey::U64(_) => 3,
        OrderKey::F64(_) => 4,
        OrderKey::String(_) => 5,
        OrderKey::Bytes(_) => 6,
    }
}
