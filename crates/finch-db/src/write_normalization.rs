use finch_types::{CollectionSchema, DataType, Doc, Value};

use crate::vector_normalization::{
    normalize_sparse_f32_pairs, round_f16_f32, truncate_saturating_i16_f32,
    truncate_saturating_i8_f32,
};

pub(crate) fn normalize_vector_fields_for_write(schema: &CollectionSchema, doc: &mut Doc) {
    for field in schema.vector_fields() {
        let Some(v) = doc.fields.remove(&field.name) else {
            continue;
        };
        if v.is_null() {
            doc.fields.insert(field.name.clone(), v);
            continue;
        }
        match field.data_type {
            DataType::VectorFp16 => match v {
                Value::VecF16(items) => {
                    let out: Vec<f32> = items.into_iter().map(|x| x.to_f32()).collect();
                    doc.fields.insert(field.name.clone(), Value::VecF32(out));
                }
                Value::VecF32(items) => {
                    let out: Vec<f32> = items.into_iter().map(round_f16_f32).collect();
                    doc.fields.insert(field.name.clone(), Value::VecF32(out));
                }
                other => {
                    doc.fields.insert(field.name.clone(), other);
                }
            },
            DataType::VectorFp64 => match v {
                Value::VecF64(items) => {
                    let out: Vec<f32> = items.into_iter().map(|x| x as f32).collect();
                    doc.fields.insert(field.name.clone(), Value::VecF32(out));
                }
                other => {
                    doc.fields.insert(field.name.clone(), other);
                }
            },
            DataType::VectorInt8 => match v {
                Value::VecI8(items) => {
                    let out: Vec<f32> = items.into_iter().map(|x| x as f32).collect();
                    doc.fields.insert(field.name.clone(), Value::VecF32(out));
                }
                Value::VecF32(items) => {
                    let out: Vec<f32> =
                        items.into_iter().map(truncate_saturating_i8_f32).collect();
                    doc.fields.insert(field.name.clone(), Value::VecF32(out));
                }
                other => {
                    doc.fields.insert(field.name.clone(), other);
                }
            },
            DataType::VectorInt16 => match v {
                Value::VecI16(items) => {
                    let out: Vec<f32> = items.into_iter().map(|x| x as f32).collect();
                    doc.fields.insert(field.name.clone(), Value::VecF32(out));
                }
                Value::VecF32(items) => {
                    let out: Vec<f32> =
                        items.into_iter().map(truncate_saturating_i16_f32).collect();
                    doc.fields.insert(field.name.clone(), Value::VecF32(out));
                }
                other => {
                    doc.fields.insert(field.name.clone(), other);
                }
            },
            DataType::VectorInt4 => match v {
                Value::VecI8(items) => {
                    let out: Vec<f32> = items.into_iter().map(|x| x as f32).collect();
                    doc.fields.insert(field.name.clone(), Value::VecF32(out));
                }
                Value::VecF32(items) => {
                    let out: Vec<f32> =
                        items.into_iter().map(truncate_saturating_i8_f32).collect();
                    doc.fields.insert(field.name.clone(), Value::VecF32(out));
                }
                other => {
                    doc.fields.insert(field.name.clone(), other);
                }
            },
            DataType::SparseFp16 | DataType::SparseFp32 => match v {
                Value::SparseF16 { indices, values } => {
                    let out_vals: Vec<f32> = values.into_iter().map(|x| x.to_f32()).collect();
                    let (indices, out_vals) = normalize_sparse_f32_pairs(indices, out_vals);
                    doc.fields.insert(
                        field.name.clone(),
                        Value::SparseF32 {
                            indices,
                            values: out_vals,
                        },
                    );
                }
                Value::SparseF32 { indices, values } => {
                    if field.data_type == DataType::SparseFp16 {
                        let out_vals: Vec<f32> = values.into_iter().map(round_f16_f32).collect();
                        let (indices, out_vals) = normalize_sparse_f32_pairs(indices, out_vals);
                        doc.fields.insert(
                            field.name.clone(),
                            Value::SparseF32 {
                                indices,
                                values: out_vals,
                            },
                        );
                    } else {
                        let (indices, values) = normalize_sparse_f32_pairs(indices, values);
                        doc.fields
                            .insert(field.name.clone(), Value::SparseF32 { indices, values });
                    }
                }
                other => {
                    doc.fields.insert(field.name.clone(), other);
                }
            },
            _ => {
                doc.fields.insert(field.name.clone(), v);
            }
        }
    }
}

pub(crate) fn normalize_binary_fields_for_write(schema: &CollectionSchema, doc: &mut Doc) {
    for field in &schema.fields {
        match field.data_type {
            DataType::Binary | DataType::Bytes => {
                let Some(v) = doc.fields.get(&field.name).cloned() else {
                    continue;
                };
                if let Value::String(s) = v {
                    doc.fields
                        .insert(field.name.clone(), Value::Bytes(s.into_bytes()));
                }
            }
            DataType::ArrayBinary => {
                let Some(v) = doc.fields.get(&field.name).cloned() else {
                    continue;
                };
                if let Value::ArrayString(items) = v {
                    let out: Vec<Vec<u8>> =
                        items.into_iter().map(|s| s.into_bytes()).collect();
                    doc.fields.insert(field.name.clone(), Value::ArrayBinary(out));
                }
            }
            _ => {}
        }
    }
}
