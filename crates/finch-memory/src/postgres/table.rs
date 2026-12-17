use super::migrations::{execute_with_hnsw_work_mem, schema_ddl_lock_key};
use super::session::PgSession;
use super::sql::{
    array_param_type, column_type, compare_sql, compared_column, list_param, push_param, quote,
    row_doc, scalar_param, string_list, Param, WriteBatch,
};
use crate::filter::{parse_filter, FilterExpr};
use crate::schema::{SPANS_COLLECTION, STATE_RECORDS_COLLECTION};
use crate::table::MemoryTable;
use finch_types::{CollectionSchema, DataType, Doc, HnswIndexParams, Status, VectorQuery, ZResult};
use parking_lot::Mutex;
use pgvector::Vector;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum ColumnKind {
    Text,
    BigInt,
    Real,
    TextArray,
    Vector,
}

pub(super) struct Column {
    pub(super) name: String,
    pub(super) kind: ColumnKind,
    pub(super) dimension: usize,
    pub(super) indexed: bool,
}

const TERM_STATS_TTL: Duration = Duration::from_secs(60);
const MAX_LEXICAL_SCORE_TERMS: usize = 64;

struct TermStatsCache {
    freqs: BTreeMap<String, f32>,
    min_freq: f32,
    loaded_at: Instant,
}

pub(super) struct PgTable {
    session: Arc<PgSession>,
    pub(super) name: String,
    columns: Vec<Column>,
    hnsw_fields: Mutex<BTreeSet<String>>,
    term_stats: Mutex<Option<TermStatsCache>>,
}

impl PgTable {
    pub(super) fn new(session: Arc<PgSession>, schema: CollectionSchema) -> ZResult<Self> {
        let columns = schema
            .fields
            .iter()
            .map(|field| {
                let kind = match field.data_type {
                    DataType::String => ColumnKind::Text,
                    DataType::Int64 => ColumnKind::BigInt,
                    DataType::Float32 => ColumnKind::Real,
                    DataType::ArrayString => ColumnKind::TextArray,
                    DataType::VectorFp32 => ColumnKind::Vector,
                    other => {
                        return Err(Status::invalid_argument(format!(
                            "postgres tables do not store {other:?} field {}",
                            field.name
                        )))
                    }
                };
                Ok(Column {
                    name: field.name.clone(),
                    kind,
                    dimension: field.dimension.unwrap_or(0),
                    indexed: field.index_params.is_some(),
                })
            })
            .collect::<ZResult<Vec<_>>>()?;
        Ok(Self {
            session,
            name: schema.name,
            columns,
            hnsw_fields: Mutex::new(BTreeSet::new()),
            term_stats: Mutex::new(None),
        })
    }

    pub(super) fn create(&self, vector_index: bool) -> ZResult<()> {
        let table = quote(&self.name);
        let mut ddl = format!(
            "CREATE TABLE {table} (pk text PRIMARY KEY, seq bigint NOT NULL{}); \
             CREATE INDEX ON {table} (seq);",
            self.columns
                .iter()
                .map(|column| format!(", {} {}", quote(&column.name), column_type(column)))
                .collect::<String>()
        );
        for column in &self.columns {
            ddl.push_str(&self.column_index_ddl(column, vector_index));
        }
        ddl.push_str(&format!(
            "CREATE INDEX ON {table} (space_id, tenant_id, user_id);"
        ));
        ddl.push_str(&scope_indexes_ddl(&self.name));
        self.session
            .with_client(|client| client.batch_execute(&ddl))
    }

    pub(super) fn add_columns(
        &self,
        present: &BTreeSet<String>,
        indexed: &BTreeSet<String>,
        vector_index: bool,
    ) -> ZResult<()> {
        let ddl = self
            .columns
            .iter()
            .map(|column| {
                if !present.contains(&column.name) {
                    format!(
                        "ALTER TABLE {} ADD COLUMN {} {};{}",
                        quote(&self.name),
                        quote(&column.name),
                        column_type(column),
                        self.column_index_ddl(column, vector_index)
                    )
                } else if column.kind != ColumnKind::Vector && !indexed.contains(&column.name) {
                    self.column_index_ddl(column, vector_index)
                } else {
                    String::new()
                }
            })
            .collect::<String>();
        self.session
            .with_client(|client| client.batch_execute(&ddl))
    }

    fn column_index_ddl(&self, column: &Column, vector_index: bool) -> String {
        let table = quote(&self.name);
        if !column.indexed {
            String::new()
        } else if column.kind == ColumnKind::Vector {
            if !vector_index {
                return String::new();
            }
            self.hnsw_fields.lock().insert(column.name.clone());
            hnsw_index_ddl(&self.name, column, None)
        } else if column.kind == ColumnKind::TextArray {
            let stats = match (self.name.as_str(), column.name.as_str()) {
                (SPANS_COLLECTION, "lexical_terms") => {
                    format!(" ALTER TABLE {table} ALTER COLUMN lexical_terms SET STATISTICS 2000;")
                }
                (STATE_RECORDS_COLLECTION, "lexical_terms") => {
                    format!(" ALTER TABLE {table} ALTER COLUMN lexical_terms SET STATISTICS 500;")
                }
                _ => String::new(),
            };
            format!(
                "CREATE INDEX ON {table} USING gin ({});{stats}",
                quote(&column.name)
            )
        } else if column.name != "space_id" {
            format!("CREATE INDEX ON {table} ({});", quote(&column.name))
        } else {
            String::new()
        }
    }

    pub(super) fn pks_where(&self, condition: &str) -> ZResult<Vec<String>> {
        let sql = format!(
            "SELECT pk FROM {} WHERE {condition} ORDER BY pk",
            quote(&self.name)
        );
        let rows = self.session.with_client(|client| client.query(&sql, &[]))?;
        Ok(rows.iter().map(|row| row.get::<_, String>(0)).collect())
    }

    pub(super) fn backfill_terms(
        &self,
        column: &str,
        pks: Vec<String>,
        terms: impl Fn(&Doc) -> ZResult<Vec<String>>,
    ) -> ZResult<()> {
        let sql = format!(
            "UPDATE {table} SET {column} = ARRAY(SELECT jsonb_array_elements_text(u.terms::jsonb)) \
             FROM unnest($1::text[], $2::text[]) AS u(pk, terms) WHERE {table}.pk = u.pk",
            table = quote(&self.name),
            column = quote(column)
        );
        for chunk in pks.chunks(1024) {
            let docs = self.fetch(chunk.to_vec())?;
            let mut keys = Vec::with_capacity(docs.len());
            let mut values = Vec::with_capacity(docs.len());
            for pk in chunk {
                let Some(doc) = docs.get(pk) else {
                    continue;
                };
                let terms = serde_json::to_string(&terms(doc)?)
                    .map_err(|e| Status::internal(e.to_string()))?;
                keys.push(pk.clone());
                values.push(terms);
            }
            self.session
                .with_client(|client| client.execute(&sql, &[&keys, &values]))?;
        }
        Ok(())
    }

    pub(super) fn load_hnsw_fields(&self) -> ZResult<()> {
        let indexes = self.session.with_client(|client| {
            client.query(
                "SELECT indexname FROM pg_indexes \
                 WHERE schemaname = current_schema() AND tablename = $1",
                &[&self.name],
            )
        })?;
        let names = indexes
            .iter()
            .map(|row| row.get::<_, String>(0))
            .collect::<BTreeSet<_>>();
        let mut fields = self.hnsw_fields.lock();
        for column in self.columns.iter().filter(|c| c.kind == ColumnKind::Vector) {
            if names.contains(&hnsw_index_name(&self.name, &column.name)) {
                fields.insert(column.name.clone());
            }
        }
        Ok(())
    }

    fn column(&self, name: &str) -> ZResult<&Column> {
        self.columns
            .iter()
            .find(|column| column.name == name)
            .ok_or_else(|| Status::invalid_argument(format!("{} has no field {name}", self.name)))
    }

    fn write(&self, docs: Vec<Doc>, replace: bool) -> ZResult<Vec<Status>> {
        self.session.check_tenant_bound(&self.name)?;
        let mut statuses = vec![Status::default(); docs.len()];
        let mut batch = WriteBatch::new(&self.columns);
        let mut position = HashMap::<&str, usize>::new();
        for (index, doc) in docs.iter().enumerate() {
            if let Some(&earlier) = position.get(doc.pk.as_str()) {
                if !replace {
                    statuses[index] =
                        Status::already_exists(format!("pk {} already exists", doc.pk));
                    continue;
                }
                batch.remove(earlier);
            }
            match self.check_fields(doc).and_then(|()| batch.push(index, doc)) {
                Ok(slot) => {
                    position.insert(doc.pk.as_str(), slot);
                }
                Err(status) => statuses[index] = status,
            }
        }
        let (indexes, mut params) = batch.finish();
        if indexes.is_empty() {
            return Ok(statuses);
        }
        let sql = self.write_sql(replace);
        let written = self.session.with_client(|client| {
            let count = i64::try_from(indexes.len()).unwrap_or(i64::MAX);
            let mut seqs = client
                .query(
                    "SELECT nextval('write_seq') FROM generate_series(1, $1::bigint)",
                    &[&count],
                )?
                .iter()
                .map(|row| row.get::<_, i64>(0))
                .collect::<Vec<_>>();
            seqs.sort_unstable();
            params.insert(1, Box::new(seqs));
            let refs = params.iter().map(|p| p.as_ref()).collect::<Vec<_>>();
            client.query(&sql, &refs)
        })?;
        if !replace {
            let written = written
                .iter()
                .map(|row| row.get::<_, String>(0))
                .collect::<std::collections::HashSet<_>>();
            for &index in &indexes {
                if !written.contains(&docs[index].pk) {
                    statuses[index] =
                        Status::already_exists(format!("pk {} already exists", docs[index].pk));
                }
            }
        }
        Ok(statuses)
    }

    fn write_sql(&self, replace: bool) -> String {
        let names = self
            .columns
            .iter()
            .map(|column| quote(&column.name))
            .collect::<Vec<_>>();
        let arrays = self
            .columns
            .iter()
            .enumerate()
            .map(|(i, column)| format!("${}::{}", i + 3, array_param_type(column)))
            .collect::<Vec<_>>();
        let values = self
            .columns
            .iter()
            .map(|column| match column.kind {
                ColumnKind::TextArray => format!(
                    "CASE WHEN u.{name} IS NULL THEN NULL \
                     ELSE ARRAY(SELECT jsonb_array_elements_text(u.{name}::jsonb)) END",
                    name = quote(&column.name)
                ),
                _ => format!("u.{}", quote(&column.name)),
            })
            .collect::<Vec<_>>();
        let on_conflict = if replace {
            format!(
                "DO UPDATE SET seq = EXCLUDED.seq{}",
                names
                    .iter()
                    .map(|name| format!(", {name} = EXCLUDED.{name}"))
                    .collect::<String>()
            )
        } else {
            "DO NOTHING".to_string()
        };
        format!(
            "INSERT INTO {table} (pk, seq, {names}) \
             SELECT u.pk, u.seq, {values} FROM unnest($1::text[], $2::bigint[], {arrays}) \
             AS u(pk, seq, {names}) ON CONFLICT (pk) {on_conflict} RETURNING pk",
            table = quote(&self.name),
            names = names.join(", "),
            values = values.join(", "),
            arrays = arrays.join(", "),
        )
    }

    fn check_fields(&self, doc: &Doc) -> Result<(), Status> {
        match doc
            .fields
            .keys()
            .find(|field| self.columns.iter().all(|column| &column.name != *field))
        {
            Some(unknown) => Err(Status::invalid_argument(format!(
                "{} has no field {unknown}",
                self.name
            ))),
            None => Ok(()),
        }
    }

    fn select_list(&self, query: Option<&VectorQuery>) -> ZResult<Vec<&Column>> {
        match query.and_then(|query| query.output_fields.as_ref()) {
            Some(fields) => fields.iter().map(|field| self.column(field)).collect(),
            None => Ok(self
                .columns
                .iter()
                .filter(|column| {
                    column.kind != ColumnKind::Vector || query.is_none_or(|q| q.include_vector)
                })
                .collect()),
        }
    }

    fn select(
        &self,
        columns: &[&Column],
        distance: Option<&str>,
        tail: &str,
        params: Vec<Param>,
    ) -> ZResult<Vec<Arc<Doc>>> {
        self.session.check_tenant_bound(&self.name)?;
        let sql = format!(
            "SELECT pk{}{} FROM {} {tail}",
            columns
                .iter()
                .map(|column| format!(", {}", quote(&column.name)))
                .collect::<String>(),
            distance.map_or(String::new(), |distance| format!(
                ", {distance} AS distance"
            )),
            quote(&self.name)
        );
        let rows = self.session.with_client(|client| {
            let refs = params.iter().map(|p| p.as_ref()).collect::<Vec<_>>();
            client.query(&sql, &refs)
        })?;
        rows.iter()
            .map(|row| row_doc(row, columns, distance.is_some()).map(Arc::new))
            .collect()
    }

    fn filter_clause(&self, query: &VectorQuery, params: &mut Vec<Param>) -> ZResult<String> {
        let expr = parse_filter(query.filter.as_deref().unwrap_or(""))?;
        let mut sql = String::new();
        self.filter_sql(&expr, &mut sql, params)?;
        Ok(sql)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "flat match over all FilterExpr variants keeps SQL translation in one place"
    )]
    fn filter_sql(
        &self,
        expr: &FilterExpr,
        sql: &mut String,
        params: &mut Vec<Param>,
    ) -> ZResult<()> {
        match expr {
            FilterExpr::AlwaysTrue => sql.push_str("TRUE"),
            FilterExpr::And(left, right) | FilterExpr::Or(left, right) => {
                let op = if matches!(expr, FilterExpr::And(..)) {
                    " AND "
                } else {
                    " OR "
                };
                sql.push('(');
                self.filter_sql(left, sql, params)?;
                sql.push_str(op);
                self.filter_sql(right, sql, params)?;
                sql.push(')');
            }
            FilterExpr::Not(inner) => {
                sql.push_str("NOT COALESCE(");
                self.filter_sql(inner, sql, params)?;
                sql.push_str(", FALSE)");
            }
            FilterExpr::IsNull(field) => sql.push_str(&format!("{} IS NULL", self.quoted(field)?)),
            FilterExpr::IsNotNull(field) => {
                sql.push_str(&format!("{} IS NOT NULL", self.quoted(field)?))
            }
            FilterExpr::Compare { field, op, value } => {
                let column = self.column(field)?;
                let placeholder = push_param(params, scalar_param(column, value)?);
                sql.push_str(&format!(
                    "{} {} {placeholder}",
                    compared_column(column, value),
                    compare_sql(op)
                ));
            }
            FilterExpr::InList {
                field,
                values,
                negated,
            } => {
                let column = self.column(field)?;
                let placeholder = push_param(params, list_param(column, values)?);
                let test = format!("{} = ANY({placeholder})", quote(&column.name));
                sql.push_str(&if *negated {
                    format!("NOT ({test})")
                } else {
                    test
                });
            }
            FilterExpr::ContainAny { field, values } | FilterExpr::ContainAll { field, values } => {
                let column = self.column(field)?;
                let placeholder = push_param(params, Box::new(string_list(values)?));
                let op = if matches!(expr, FilterExpr::ContainAny { .. }) {
                    "&&"
                } else {
                    "@>"
                };
                sql.push_str(&format!("{} {op} {placeholder}", quote(&column.name)));
            }
            FilterExpr::LikePattern { field, pattern } => {
                let placeholder = push_param(params, Box::new(pattern.clone()));
                sql.push_str(&format!("{} LIKE {placeholder}", self.quoted(field)?));
            }
            FilterExpr::HasPrefix { field, prefix } => {
                let placeholder = push_param(params, Box::new(prefix.clone()));
                sql.push_str(&format!(
                    "starts_with({}, {placeholder})",
                    self.quoted(field)?
                ));
            }
            FilterExpr::HasSuffix { field, suffix } => {
                let placeholder = push_param(params, Box::new(suffix.clone()));
                sql.push_str(&format!(
                    "right({}, char_length({placeholder}::text)) = {placeholder}::text",
                    self.quoted(field)?
                ));
            }
            FilterExpr::ArrayLengthCompare { field, op, len } => sql.push_str(&format!(
                "cardinality({}) {} {len}",
                self.quoted(field)?,
                compare_sql(op)
            )),
        }
        Ok(())
    }

    fn quoted(&self, field: &str) -> ZResult<String> {
        self.column(field).map(|column| quote(&column.name))
    }
}

impl MemoryTable for PgTable {
    fn insert(&self, docs: Vec<Doc>) -> ZResult<Vec<Status>> {
        self.write(docs, false)
    }

    fn upsert(&self, docs: Vec<Doc>) -> ZResult<Vec<Status>> {
        self.write(docs, true)
    }

    fn fetch(&self, pks: Vec<String>) -> ZResult<HashMap<String, Arc<Doc>>> {
        let columns = self.columns.iter().collect::<Vec<_>>();
        let docs = self.select(&columns, None, "WHERE pk = ANY($1)", vec![Box::new(pks)])?;
        Ok(docs.into_iter().map(|doc| (doc.pk.clone(), doc)).collect())
    }

    fn scan_filter_only(&self, query: VectorQuery) -> ZResult<Vec<Arc<Doc>>> {
        let mut params = Vec::new();
        let filter = self.filter_clause(&query, &mut params)?;
        let columns = self.select_list(Some(&query))?;
        self.select(
            &columns,
            None,
            &format!("WHERE {filter} ORDER BY seq"),
            params,
        )
    }

    fn scan_prefix(&self, mut query: VectorQuery, limit: usize) -> ZResult<Vec<Arc<Doc>>> {
        query.query_vector.clear();
        query.topk = limit;
        self.query(query)
    }

    fn count_up_to(&self, query: VectorQuery, limit: usize) -> ZResult<usize> {
        if limit == 0 {
            return Ok(0);
        }
        self.session.check_tenant_bound(&self.name)?;
        let mut params = Vec::new();
        let filter = self.filter_clause(&query, &mut params)?;
        let limit = i64::try_from(limit).unwrap_or(i64::MAX);
        let sql = format!(
            "SELECT count(*) FROM (SELECT 1 FROM {} WHERE {filter} LIMIT {limit}) sub",
            quote(&self.name)
        );
        let count: i64 = self.session.with_client(|client| {
            let refs = params.iter().map(|p| p.as_ref()).collect::<Vec<_>>();
            client.query_one(&sql, &refs).map(|row| row.get(0))
        })?;
        Ok(usize::try_from(count).unwrap_or(0))
    }

    fn search_lexical(
        &self,
        query: VectorQuery,
        terms: &[String],
        min_results: usize,
        limit: usize,
    ) -> ZResult<Vec<Arc<Doc>>> {
        if terms.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let columns = self.select_list(Some(&query))?;
        let min_results = min_results.min(limit);
        if terms.len() == 1 {
            return self.run_lexical_pass(LexicalPass {
                columns: &columns,
                query: &query,
                scored_terms: &[],
                filter: LexicalFilter::Overlap {
                    primary: terms,
                    secondary: None,
                },
                seen_pks: &[],
                limit,
            });
        }
        let (freqs, rare_default) = self.lexical_term_freqs();
        if freqs.is_empty() {
            let scored = terms
                .iter()
                .map(|term| (term.clone(), 1.0f32))
                .collect::<Vec<_>>();
            return self.run_lexical_pass(LexicalPass {
                columns: &columns,
                query: &query,
                scored_terms: &scored,
                filter: LexicalFilter::Overlap {
                    primary: terms,
                    secondary: None,
                },
                seen_pks: &[],
                limit,
            });
        }
        let plan = plan_lexical_terms(terms, &freqs, rare_default);
        self.search_lexical_analyzed(&columns, &query, &plan, min_results, limit)
    }

    fn scan_rare_terms(
        &self,
        query: VectorQuery,
        terms: &[String],
        max_rows_per_term: usize,
    ) -> ZResult<(Vec<String>, Vec<Arc<Doc>>)> {
        if terms.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        self.session.check_tenant_bound(&self.name)?;
        let columns = self.select_list(Some(&query))?;
        let mut count_params = Vec::new();
        let filter = self.filter_clause(&query, &mut count_params)?;
        count_params.push(Box::new(terms.to_vec()));
        let p_terms = count_params.len();
        let probe_limit = i64::try_from(max_rows_per_term.saturating_add(1)).unwrap_or(i64::MAX);
        let count_sql = format!(
            "SELECT t.term \
             FROM unnest(${p_terms}::text[]) WITH ORDINALITY AS t(term, ord) \
             CROSS JOIN LATERAL ( \
                 SELECT count(*) AS cnt FROM ( \
                     SELECT 1 FROM {} \
                     WHERE ({filter}) AND lexical_terms @> ARRAY[t.term] \
                     LIMIT {probe_limit} \
                 ) sub \
             ) c \
             WHERE c.cnt <= {} \
             ORDER BY t.ord",
            quote(&self.name),
            i64::try_from(max_rows_per_term).unwrap_or(i64::MAX),
        );
        let rare = self
            .session
            .with_client(|client| {
                let refs = count_params.iter().map(|p| p.as_ref()).collect::<Vec<_>>();
                client.query(&count_sql, &refs)
            })?
            .into_iter()
            .map(|row| row.get::<_, String>(0))
            .collect::<Vec<_>>();
        if rare.is_empty() {
            return Ok((rare, Vec::new()));
        }
        let mut fetch_params = Vec::new();
        let fetch_filter = self.filter_clause(&query, &mut fetch_params)?;
        fetch_params.push(Box::new(rare.clone()));
        let p_rare = fetch_params.len();
        let tail =
            format!("WHERE ({fetch_filter}) AND lexical_terms && ${p_rare}::text[] ORDER BY seq");
        let docs = self.select(&columns, None, &tail, fetch_params)?;
        Ok((rare, docs))
    }

    fn query(&self, query: VectorQuery) -> ZResult<Vec<Arc<Doc>>> {
        let columns = self.select_list(Some(&query))?;
        let limit = i64::try_from(query.topk).unwrap_or(i64::MAX);
        if query.query_vector.is_empty() {
            let mut params = Vec::new();
            let filter = self.filter_clause(&query, &mut params)?;
            let tail = format!("WHERE {filter} ORDER BY seq LIMIT {limit}");
            return self.select(&columns, None, &tail, params);
        }
        let vector = self.column(&query.field_name)?;
        if vector.kind != ColumnKind::Vector {
            return Err(Status::invalid_argument(format!(
                "{} is not a vector field",
                vector.name
            )));
        }
        let filter_params = || -> ZResult<(String, Vec<Param>)> {
            let mut params: Vec<Param> = vec![Box::new(Vector::from(query.query_vector.clone()))];
            let filter = self.filter_clause(&query, &mut params)?;
            Ok((filter, params))
        };
        let field = quote(&vector.name);
        if self.hnsw_fields.lock().contains(&vector.name) {
            let dim = vector.dimension;
            let (filter, params) = filter_params()?;
            let tail =
                format!("WHERE {field} IS NOT NULL AND ({filter}) ORDER BY distance LIMIT {limit}");
            let distance = format!("({field})::halfvec({dim}) <=> $1::vector::halfvec({dim})");
            let mut hits = self.select(&columns, Some(&distance), &tail, params)?;
            if hits.len() >= query.topk {
                hits.sort_by(|a, b| a.score.total_cmp(&b.score).then_with(|| a.pk.cmp(&b.pk)));
                return Ok(hits);
            }
        }
        let (filter, params) = filter_params()?;
        let tail = format!(
            "WHERE {field} IS NOT NULL AND ({filter}) ORDER BY distance, seq LIMIT {limit}"
        );
        self.select(&columns, Some(&format!("{field} <=> $1")), &tail, params)
    }

    fn delete(&self, filter: &str) -> ZResult<usize> {
        if filter.trim().is_empty() {
            return Err(Status::invalid_argument("a delete needs a filter"));
        }
        let mut params = Vec::new();
        let mut condition = String::new();
        self.filter_sql(&parse_filter(filter)?, &mut condition, &mut params)?;
        let sql = format!("DELETE FROM {} WHERE {condition}", quote(&self.name));
        let deleted = self.session.with_client(|client| {
            let refs = params.iter().map(|p| p.as_ref()).collect::<Vec<_>>();
            client.execute(&sql, &refs)
        })?;
        Ok(usize::try_from(deleted).unwrap_or(usize::MAX))
    }

    fn create_hnsw_index(
        &self,
        field: &str,
        params: HnswIndexParams,
        _concurrency: Option<usize>,
    ) -> ZResult<()> {
        let column = self.column(field)?;
        let ddl = format!(
            "{} ANALYZE {};",
            hnsw_index_ddl(&self.name, column, Some(&params)),
            quote(&self.name)
        );
        if self.session.in_transaction() {
            execute_with_hnsw_work_mem(&self.session, &ddl)?;
        } else {
            let lock = schema_ddl_lock_key(&self.session.schema);
            self.session.begin_write(&[(&[], Some(lock))], None)?;
            let outcome = execute_with_hnsw_work_mem(&self.session, &ddl);
            self.session.finish(outcome)?;
        }
        self.hnsw_fields.lock().insert(column.name.clone());
        *self.term_stats.lock() = None;
        Ok(())
    }
}

pub(super) fn scope_indexes_ddl(table: &str) -> String {
    let quoted = quote(table);
    format!(
        "CREATE INDEX IF NOT EXISTS {} ON {quoted} (space_id, user_id) WHERE user_id IS NOT NULL; \
         CREATE INDEX IF NOT EXISTS {} ON {quoted} (space_id, project_id, thread_id) WHERE project_id IS NOT NULL; \
         CREATE INDEX IF NOT EXISTS {} ON {quoted} (space_id, thread_id) WHERE thread_id IS NOT NULL;",
        quote(&format!("{table}_scope_user_idx")),
        quote(&format!("{table}_scope_project_thread_idx")),
        quote(&format!("{table}_scope_thread_idx")),
    )
}

impl PgTable {
    fn lexical_term_freqs(&self) -> (BTreeMap<String, f32>, f32) {
        let guard = self.term_stats.lock();
        if let Some(cache) = guard.as_ref() {
            if cache.loaded_at.elapsed() < TERM_STATS_TTL {
                return (cache.freqs.clone(), cache.min_freq);
            }
        }
        drop(guard);
        let loaded = self.session.with_client(|client| {
            client.query(
                "SELECT s.elem, s.freq \
                 FROM pg_stats, \
                      LATERAL unnest(most_common_elems::text::text[], most_common_elem_freqs) AS s(elem, freq) \
                 WHERE schemaname = current_schema() \
                   AND tablename = $1 \
                   AND attname = 'lexical_terms' \
                   AND s.elem IS NOT NULL \
                   AND s.freq IS NOT NULL",
                &[&self.name],
            )
        });
        let mut freqs = BTreeMap::new();
        let mut min_freq = 0.002f32;
        if let Ok(rows) = loaded {
            let mut observed_min = f32::INFINITY;
            for row in rows {
                let elem: String = row.get(0);
                let freq: f32 = row.get(1);
                if !elem.is_empty() && freq.is_finite() && freq > 0.0 {
                    observed_min = observed_min.min(freq);
                    freqs.insert(elem, freq.clamp(1e-5, 0.9999));
                }
            }
            if observed_min.is_finite() {
                min_freq = (observed_min * 0.5).clamp(1e-5, 0.005);
            }
        }
        let mut guard = self.term_stats.lock();
        *guard = Some(TermStatsCache {
            freqs: freqs.clone(),
            min_freq,
            loaded_at: Instant::now(),
        });
        (freqs, min_freq)
    }

    fn search_lexical_analyzed(
        &self,
        columns: &[&Column],
        query: &VectorQuery,
        plan: &LexicalPlan,
        min_results: usize,
        limit: usize,
    ) -> ZResult<Vec<Arc<Doc>>> {
        let effective_limit = if min_results < limit {
            limit.min(128).max(min_results)
        } else {
            limit
        };
        let mut results = Vec::new();
        let mut seen_pks = Vec::new();
        let filters = [
            (plan.anchors.len() >= 2).then_some(LexicalFilter::AnchorPairs(&plan.anchors)),
            (!plan.secondary.is_empty()).then_some(LexicalFilter::Overlap {
                primary: &plan.anchors,
                secondary: Some(&plan.secondary),
            }),
            (!plan.anchors.is_empty()).then_some(LexicalFilter::Overlap {
                primary: &plan.anchors,
                secondary: None,
            }),
            (plan.informative.len() > plan.anchors.len()).then_some(LexicalFilter::Overlap {
                primary: &plan.informative,
                secondary: None,
            }),
            (plan.all_sorted.len() > plan.informative.len()).then_some(LexicalFilter::Overlap {
                primary: &plan.all_sorted,
                secondary: None,
            }),
        ];
        for filter in filters.into_iter().flatten() {
            if results.len() >= min_results {
                break;
            }
            let remaining = effective_limit.saturating_sub(results.len());
            if remaining == 0 {
                break;
            }
            let batch = self.run_lexical_pass(LexicalPass {
                columns,
                query,
                scored_terms: &plan.scored,
                filter,
                seen_pks: &seen_pks,
                limit: remaining,
            })?;
            for doc in batch {
                seen_pks.push(doc.pk.clone());
                results.push(doc);
            }
        }
        Ok(results)
    }

    fn run_lexical_pass(&self, pass: LexicalPass<'_>) -> ZResult<Vec<Arc<Doc>>> {
        let mut params = Vec::new();
        let filter = self.filter_clause(pass.query, &mut params)?;
        let mut cond = match pass.filter {
            LexicalFilter::Overlap { primary, secondary } => {
                params.push(Box::new(primary.to_vec()));
                let p_primary = params.len();
                let mut clause = if primary.len() == 1 && pass.scored_terms.is_empty() {
                    format!("({filter}) AND lexical_terms @> ${p_primary}::text[]")
                } else {
                    format!("({filter}) AND lexical_terms && ${p_primary}::text[]")
                };
                if let Some(sec) = secondary {
                    params.push(Box::new(sec.to_vec()));
                    let p_sec = params.len();
                    clause.push_str(&format!(" AND lexical_terms && ${p_sec}::text[]"));
                }
                clause
            }
            LexicalFilter::AnchorPairs(anchors) => {
                let mut pair_clauses = Vec::new();
                for i in 0..anchors.len() {
                    for j in (i + 1)..anchors.len() {
                        params.push(Box::new(vec![anchors[i].clone(), anchors[j].clone()]));
                        let p_pair = params.len();
                        pair_clauses.push(format!("lexical_terms @> ${p_pair}::text[]"));
                    }
                }
                if pair_clauses.is_empty() {
                    return Ok(Vec::new());
                }
                format!("({filter}) AND ({})", pair_clauses.join(" OR "))
            }
        };
        if !pass.seen_pks.is_empty() {
            params.push(Box::new(pass.seen_pks.to_vec()));
            let p_seen = params.len();
            cond.push_str(&format!(" AND NOT (pk = ANY(${p_seen}::text[]))"));
        }
        let limit = i64::try_from(pass.limit).unwrap_or(i64::MAX);
        let tail = if pass.scored_terms.len() <= 1 {
            format!("WHERE {cond} ORDER BY seq LIMIT {limit}")
        } else {
            let mut score_parts =
                Vec::with_capacity(pass.scored_terms.len().min(MAX_LEXICAL_SCORE_TERMS));
            for (term, weight) in pass.scored_terms.iter().take(MAX_LEXICAL_SCORE_TERMS) {
                params.push(Box::new(term.clone()));
                let p_term = params.len();
                params.push(Box::new(*weight));
                let p_weight = params.len();
                score_parts.push(format!(
                    "CASE WHEN ${p_term}::text = ANY(lexical_terms) THEN ${p_weight}::real ELSE 0.0::real END"
                ));
            }
            let score_expr = score_parts.join(" + ");
            format!(
                "WHERE {cond} ORDER BY ({score_expr}) DESC, cardinality(lexical_terms) ASC, seq ASC LIMIT {limit}"
            )
        };
        self.select(pass.columns, None, &tail, params)
    }
}

struct LexicalPlan {
    scored: Vec<(String, f32)>,
    anchors: Vec<String>,
    secondary: Vec<String>,
    informative: Vec<String>,
    all_sorted: Vec<String>,
}

fn plan_lexical_terms(
    terms: &[String],
    freqs: &BTreeMap<String, f32>,
    rare_default: f32,
) -> LexicalPlan {
    let mut ranked = terms
        .iter()
        .map(|term| {
            let freq = freqs.get(term).copied().unwrap_or(rare_default);
            let idf = ((1.0 - freq + 0.001) / (freq + 0.001) + 1.0).ln();
            (term.clone(), freq, idf)
        })
        .collect::<Vec<_>>();
    ranked.sort_by(|a, b| {
        a.1.total_cmp(&b.1)
            .then_with(|| b.0.len().cmp(&a.0.len()))
            .then_with(|| a.0.cmp(&b.0))
    });
    let scored = ranked
        .iter()
        .map(|(term, _, idf)| (term.clone(), *idf))
        .collect::<Vec<_>>();
    let all_sorted = ranked
        .iter()
        .map(|(term, _, _)| term.clone())
        .collect::<Vec<_>>();
    let informative = ranked
        .iter()
        .filter(|(_, freq, _)| *freq < 0.25)
        .map(|(term, _, _)| term.clone())
        .collect::<Vec<_>>();
    let pool = if informative.len() >= 2 {
        &informative
    } else {
        &all_sorted
    };
    let rare = ranked
        .iter()
        .filter(|(_, freq, _)| *freq < 0.02)
        .take(3)
        .map(|(term, _, _)| term.clone())
        .collect::<Vec<_>>();
    let (anchors, secondary) = if !rare.is_empty() && rare.len() < pool.len() {
        let rare_set = rare.iter().cloned().collect::<BTreeSet<_>>();
        let sec = pool
            .iter()
            .filter(|t| !rare_set.contains(*t))
            .cloned()
            .collect::<Vec<_>>();
        (rare, sec)
    } else {
        let split = (pool.len() / 2).clamp(1, 4);
        (pool[..split].to_vec(), pool[split..].to_vec())
    };
    LexicalPlan {
        scored,
        anchors,
        secondary,
        informative,
        all_sorted,
    }
}

enum LexicalFilter<'a> {
    Overlap {
        primary: &'a [String],
        secondary: Option<&'a [String]>,
    },
    AnchorPairs(&'a [String]),
}

struct LexicalPass<'a> {
    columns: &'a [&'a Column],
    query: &'a VectorQuery,
    scored_terms: &'a [(String, f32)],
    filter: LexicalFilter<'a>,
    seen_pks: &'a [String],
    limit: usize,
}

pub(super) fn hnsw_index_ddl(
    table: &str,
    column: &Column,
    params: Option<&HnswIndexParams>,
) -> String {
    let with = params.map_or(String::new(), |params| {
        format!(
            " WITH (m = {}, ef_construction = {})",
            params.m, params.ef_construction
        )
    });
    format!(
        "CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (({}::halfvec({})) halfvec_cosine_ops){with};",
        quote(&hnsw_index_name(table, &column.name)),
        quote(table),
        quote(&column.name),
        column.dimension
    )
}

pub(super) fn hnsw_index_name(table: &str, field: &str) -> String {
    format!("{table}_{field}_hnsw")
}
