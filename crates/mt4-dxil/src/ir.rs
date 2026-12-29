//! Clean-room LLVM 3.7 bitcode module and SSA function IR decoder for DXIL.

use std::collections::HashMap;

use crate::bitstream::{
    parse_bitcode_module, Block, Record, BLOCK_CONSTANTS, BLOCK_FUNCTION, BLOCK_METADATA,
    BLOCK_TYPE, BLOCK_VALUE_SYMTAB,
};
use crate::DxilError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LlvmType {
    Void,
    Half,
    Float,
    Double,
    Int(u32),
    Label,
    Metadata,
    Opaque,
    Pointer {
        pointee: usize,
        addr_space: u32,
    },
    Array {
        len: u64,
        elem: usize,
    },
    Vector {
        len: u64,
        elem: usize,
    },
    Struct {
        name: Option<String>,
        fields: Vec<usize>,
    },
    Function {
        ret: usize,
        params: Vec<usize>,
        is_vararg: bool,
    },
}

#[derive(Clone, Debug)]
pub enum ConstVal {
    Null(usize),
    Undef(usize),
    Int(usize, u64),
    FloatBits(usize, u64),
    Aggregate(usize, Vec<usize>),
    Data(usize, Vec<u64>),
    Bytes(usize, Vec<u8>),
    Cast(usize, u32, usize),
    Gep(usize, Vec<usize>),
    BinOp(usize, u32, usize, usize),
    Other(usize),
}

#[derive(Clone, Debug)]
pub struct GlobalVar {
    pub value_id: usize,
    pub name: String,
    pub ty: usize,
    pub pointee_ty: usize,
    pub addr_space: u32,
    pub is_const: bool,
    pub init_val: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct FunctionDecl {
    pub value_id: usize,
    pub name: String,
    pub fn_ty: usize,
    pub is_proto: bool,
}

#[derive(Clone, Debug)]
pub enum MdNode {
    Null,
    String(String),
    Value(usize, usize),
    Tuple(Vec<Option<usize>>),
}

#[derive(Clone, Debug)]
pub enum InstKind {
    BinOp {
        op: u32,
        lhs: usize,
        rhs: usize,
        fast_math_flags: u32,
    },
    Cast {
        op: u32,
        src: usize,
        dst_ty: usize,
    },
    Cmp {
        pred: u32,
        lhs: usize,
        rhs: usize,
    },
    Select {
        cond: usize,
        true_val: usize,
        false_val: usize,
    },
    ExtractVal {
        agg: usize,
        indices: Vec<u32>,
    },
    InsertVal {
        agg: usize,
        val: usize,
        indices: Vec<u32>,
    },
    ExtractElem {
        vec: usize,
        idx: usize,
    },
    InsertElem {
        vec: usize,
        val: usize,
        idx: usize,
    },
    ShuffleVec {
        v0: usize,
        v1: usize,
        mask: usize,
    },
    Alloca {
        elem_ty: usize,
        count_val: usize,
    },
    Gep {
        ptr: usize,
        indices: Vec<usize>,
    },
    Load {
        ptr: usize,
    },
    Store {
        ptr: usize,
        val: usize,
    },
    AtomicRmw {
        op: u32,
        ptr: usize,
        val: usize,
    },
    CmpXchg {
        ptr: usize,
        cmp: usize,
        new_val: usize,
    },
    Fence,
    Phi {
        incoming: Vec<(usize, usize)>,
    },
    Call {
        callee: usize,
        args: Vec<usize>,
    },
    Br {
        target: usize,
    },
    CondBr {
        cond: usize,
        true_bb: usize,
        false_bb: usize,
    },
    Switch {
        cond: usize,
        default_bb: usize,
        cases: Vec<(usize, usize)>,
    },
    Ret {
        val: Option<usize>,
    },
    Unreachable,
}

#[derive(Clone, Debug)]
pub struct Inst {
    pub value_id: Option<usize>,
    pub ty: usize,
    pub kind: InstKind,
}

#[derive(Clone, Debug)]
pub struct BasicBlock {
    pub instructions: Vec<Inst>,
}

#[derive(Clone, Debug)]
pub struct FunctionBody {
    pub decl_idx: usize,
    pub param_value_ids: Vec<(usize, usize)>,
    pub local_consts: HashMap<usize, ConstVal>,
    pub value_types: HashMap<usize, usize>,
    pub blocks: Vec<BasicBlock>,
}

#[derive(Clone, Debug)]
pub struct LlvmModule {
    pub types: Vec<LlvmType>,
    pub globals: Vec<GlobalVar>,
    pub functions: Vec<FunctionDecl>,
    pub global_consts: HashMap<usize, ConstVal>,
    pub value_types: HashMap<usize, usize>,
    pub value_names: HashMap<usize, String>,
    pub metadata: Vec<MdNode>,
    pub named_metadata: HashMap<String, Vec<usize>>,
    pub bodies: Vec<FunctionBody>,
    pub num_module_values: usize,
}

fn decode_signed_vbr(v: u64) -> i64 {
    let shifted = (v >> 1) as i64;
    if (v & 1) != 0 {
        if v == 1 {
            i64::MIN
        } else {
            -shifted
        }
    } else {
        shifted
    }
}

fn ops_to_string(ops: &[u64]) -> String {
    let bytes: Vec<u8> = ops.iter().map(|&v| v as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

impl LlvmModule {
    pub fn parse(bitcode: &[u8]) -> Result<Self, DxilError> {
        let root = parse_bitcode_module(bitcode)?;

        let mut types = Vec::new();
        for sb in &root.subblocks {
            if sb.id == BLOCK_TYPE {
                parse_type_block(sb, &mut types)?;
            }
        }

        let mut globals = Vec::new();
        let mut functions = Vec::new();
        let mut value_types: HashMap<usize, usize> = HashMap::new();
        let mut next_vid = 0usize;

        for rec in &root.records {
            match rec.code {
                // MODULE_CODE_GLOBALVAR = 7
                7 => {
                    if rec.ops.len() < 4 {
                        return Err(DxilError::IrDecodeError("truncated GLOBALVAR record".into()));
                    }
                    let raw_ty = rec.ops[0] as usize;
                    let flags = rec.ops[1];
                    let is_const = (flags & 1) != 0;
                    let explicit_ty = (flags & 2) != 0;
                    let addr_space = (flags >> 2) as u32;
                    let init_val = if rec.ops[2] == 0 {
                        None
                    } else {
                        Some((rec.ops[2] - 1) as usize)
                    };
                    let (ty, pointee_ty) = if explicit_ty {
                        let ptr_ty = types.len();
                        types.push(LlvmType::Pointer {
                            pointee: raw_ty,
                            addr_space,
                        });
                        (ptr_ty, raw_ty)
                    } else {
                        let pointee = match types.get(raw_ty) {
                            Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                            _ => raw_ty,
                        };
                        (raw_ty, pointee)
                    };
                    let vid = next_vid;
                    next_vid += 1;
                    value_types.insert(vid, ty);
                    globals.push(GlobalVar {
                        value_id: vid,
                        name: String::new(),
                        ty,
                        pointee_ty,
                        addr_space,
                        is_const,
                        init_val,
                    });
                }
                // MODULE_CODE_FUNCTION = 8
                8 => {
                    if rec.ops.len() < 3 {
                        return Err(DxilError::IrDecodeError("truncated FUNCTION record".into()));
                    }
                    let fn_ty = rec.ops[0] as usize;
                    let is_proto = rec.ops[2] != 0;
                    let vid = next_vid;
                    next_vid += 1;
                    value_types.insert(vid, fn_ty);
                    functions.push(FunctionDecl {
                        value_id: vid,
                        name: String::new(),
                        fn_ty,
                        is_proto,
                    });
                }
                // MODULE_CODE_ALIAS = 9
                9 => {
                    let ty = rec.ops.first().copied().unwrap_or(0) as usize;
                    let vid = next_vid;
                    next_vid += 1;
                    value_types.insert(vid, ty);
                }
                _ => {}
            }
        }

        let mut global_consts = HashMap::new();
        for sb in &root.subblocks {
            if sb.id == BLOCK_CONSTANTS {
                parse_constants_block(sb, &types, &mut next_vid, &mut value_types, &mut global_consts)?;
            }
        }
        let num_module_values = next_vid;

        let mut value_names = HashMap::new();
        for sb in &root.subblocks {
            if sb.id == BLOCK_VALUE_SYMTAB {
                parse_symtab_block(sb, &mut value_names);
            }
        }
        for g in &mut globals {
            if let Some(n) = value_names.get(&g.value_id) {
                g.name = n.clone();
            }
        }
        for f in &mut functions {
            if let Some(n) = value_names.get(&f.value_id) {
                f.name = n.clone();
            }
        }

        let mut metadata = Vec::new();
        let mut named_metadata = HashMap::new();
        for sb in &root.subblocks {
            if sb.id == BLOCK_METADATA {
                parse_metadata_block(sb, &mut metadata, &mut named_metadata)?;
            }
        }

        let defined_fn_indices: Vec<usize> = functions
            .iter()
            .enumerate()
            .filter_map(|(i, f)| (!f.is_proto).then_some(i))
            .collect();

        let mut bodies = Vec::new();
        let mut fn_body_cursor = 0usize;
        for sb in &root.subblocks {
            if sb.id == BLOCK_FUNCTION {
                let decl_idx = *defined_fn_indices.get(fn_body_cursor).ok_or_else(|| {
                    DxilError::IrDecodeError("more FUNCTION_BLOCKs than defined functions".into())
                })?;
                fn_body_cursor += 1;
                let body = parse_function_block(
                    sb,
                    decl_idx,
                    &functions[decl_idx],
                    &types,
                    &global_consts,
                    num_module_values,
                    &value_types,
                )?;
                bodies.push(body);
            }
        }

        Ok(Self {
            types,
            globals,
            functions,
            global_consts,
            value_types,
            value_names,
            metadata,
            named_metadata,
            bodies,
            num_module_values,
        })
    }

    pub fn type_of(&self, ty_id: usize) -> Option<&LlvmType> {
        self.types.get(ty_id)
    }

    pub fn void_ty(&self) -> Option<usize> {
        self.types.iter().position(|t| *t == LlvmType::Void)
    }

    pub fn deref_pointee(&self, ptr_ty: usize) -> Option<usize> {
        match self.types.get(ptr_ty) {
            Some(LlvmType::Pointer { pointee, .. }) => Some(*pointee),
            _ => None,
        }
    }
}

fn parse_type_block(blk: &Block, types: &mut Vec<LlvmType>) -> Result<(), DxilError> {
    let mut pending_struct_name: Option<String> = None;
    for rec in &blk.records {
        match rec.code {
            1 => {} // NUMENTRY
            2 => types.push(LlvmType::Void),
            3 => types.push(LlvmType::Float),
            4 => types.push(LlvmType::Double),
            5 => types.push(LlvmType::Label),
            6 => {
                let _ = pending_struct_name.take();
                types.push(LlvmType::Opaque);
            }
            7 => {
                let bits = rec.ops.first().copied().unwrap_or(32) as u32;
                types.push(LlvmType::Int(bits));
            }
            8 => {
                let pointee = rec.ops.first().copied().unwrap_or(0) as usize;
                let addr_space = rec.ops.get(1).copied().unwrap_or(0) as u32;
                types.push(LlvmType::Pointer {
                    pointee,
                    addr_space,
                });
            }
            9 => {
                if rec.ops.len() < 3 {
                    return Err(DxilError::IrDecodeError("truncated FUNCTION_OLD type".into()));
                }
                let is_vararg = rec.ops[0] != 0;
                let ret = rec.ops[2] as usize;
                let params = rec.ops[3..].iter().map(|&v| v as usize).collect();
                types.push(LlvmType::Function {
                    ret,
                    params,
                    is_vararg,
                });
            }
            10 => types.push(LlvmType::Half),
            11 => {
                if rec.ops.len() < 2 {
                    return Err(DxilError::IrDecodeError("truncated ARRAY type".into()));
                }
                types.push(LlvmType::Array {
                    len: rec.ops[0],
                    elem: rec.ops[1] as usize,
                });
            }
            12 => {
                if rec.ops.len() < 2 {
                    return Err(DxilError::IrDecodeError("truncated VECTOR type".into()));
                }
                types.push(LlvmType::Vector {
                    len: rec.ops[0],
                    elem: rec.ops[1] as usize,
                });
            }
            16 => types.push(LlvmType::Metadata),
            18 => {
                let fields = rec.ops.get(1..).unwrap_or(&[]).iter().map(|&v| v as usize).collect();
                types.push(LlvmType::Struct { name: None, fields });
            }
            19 => {
                pending_struct_name = Some(ops_to_string(&rec.ops));
            }
            20 => {
                let fields = rec.ops.get(1..).unwrap_or(&[]).iter().map(|&v| v as usize).collect();
                types.push(LlvmType::Struct {
                    name: pending_struct_name.take(),
                    fields,
                });
            }
            21 => {
                if rec.ops.len() < 2 {
                    return Err(DxilError::IrDecodeError("truncated FUNCTION type".into()));
                }
                let is_vararg = rec.ops[0] != 0;
                let ret = rec.ops[1] as usize;
                let params = rec.ops[2..].iter().map(|&v| v as usize).collect();
                types.push(LlvmType::Function {
                    ret,
                    params,
                    is_vararg,
                });
            }
            _ => {
                types.push(LlvmType::Opaque);
            }
        }
    }
    Ok(())
}

fn parse_constants_block(
    blk: &Block,
    _types: &[LlvmType],
    next_vid: &mut usize,
    value_types: &mut HashMap<usize, usize>,
    consts: &mut HashMap<usize, ConstVal>,
) -> Result<(), DxilError> {
    let mut cur_ty = 0usize;
    for rec in &blk.records {
        match rec.code {
            1 => {
                cur_ty = rec.ops.first().copied().unwrap_or(0) as usize;
                continue;
            }
            2 => {
                let vid = *next_vid;
                *next_vid += 1;
                value_types.insert(vid, cur_ty);
                consts.insert(vid, ConstVal::Null(cur_ty));
            }
            3 => {
                let vid = *next_vid;
                *next_vid += 1;
                value_types.insert(vid, cur_ty);
                consts.insert(vid, ConstVal::Undef(cur_ty));
            }
            4 => {
                let raw = rec.ops.first().copied().unwrap_or(0);
                let signed = decode_signed_vbr(raw) as u64;
                let vid = *next_vid;
                *next_vid += 1;
                value_types.insert(vid, cur_ty);
                consts.insert(vid, ConstVal::Int(cur_ty, signed));
            }
            5 => {
                let raw = rec.ops.first().copied().unwrap_or(0);
                let signed = decode_signed_vbr(raw) as u64;
                let vid = *next_vid;
                *next_vid += 1;
                value_types.insert(vid, cur_ty);
                consts.insert(vid, ConstVal::Int(cur_ty, signed));
            }
            6 => {
                let bits = rec.ops.first().copied().unwrap_or(0);
                let vid = *next_vid;
                *next_vid += 1;
                value_types.insert(vid, cur_ty);
                consts.insert(vid, ConstVal::FloatBits(cur_ty, bits));
            }
            7 => {
                let elems = rec.ops.iter().map(|&v| v as usize).collect();
                let vid = *next_vid;
                *next_vid += 1;
                value_types.insert(vid, cur_ty);
                consts.insert(vid, ConstVal::Aggregate(cur_ty, elems));
            }
            8 | 9 => {
                let mut bytes: Vec<u8> = rec.ops.iter().map(|&v| v as u8).collect();
                if rec.code == 9 {
                    bytes.push(0);
                }
                let vid = *next_vid;
                *next_vid += 1;
                value_types.insert(vid, cur_ty);
                consts.insert(vid, ConstVal::Bytes(cur_ty, bytes));
            }
            10 => {
                let op = rec.ops.first().copied().unwrap_or(0) as u32;
                let lhs = rec.ops.get(1).copied().unwrap_or(0) as usize;
                let rhs = rec.ops.get(2).copied().unwrap_or(0) as usize;
                let vid = *next_vid;
                *next_vid += 1;
                value_types.insert(vid, cur_ty);
                consts.insert(vid, ConstVal::BinOp(cur_ty, op, lhs, rhs));
            }
            11 => {
                let op = rec.ops.first().copied().unwrap_or(0) as u32;
                let src = rec.ops.get(2).copied().unwrap_or(0) as usize;
                let vid = *next_vid;
                *next_vid += 1;
                value_types.insert(vid, cur_ty);
                consts.insert(vid, ConstVal::Cast(cur_ty, op, src));
            }
            12 | 20 => {
                let mut vals = Vec::new();
                let mut idx = 0usize;
                // ConstantExpr GEP has (type, val) pairs
                while idx + 1 < rec.ops.len() {
                    vals.push(rec.ops[idx + 1] as usize);
                    idx += 2;
                }
                let vid = *next_vid;
                *next_vid += 1;
                value_types.insert(vid, cur_ty);
                consts.insert(vid, ConstVal::Gep(cur_ty, vals));
            }
            22 => {
                let vid = *next_vid;
                *next_vid += 1;
                value_types.insert(vid, cur_ty);
                consts.insert(vid, ConstVal::Data(cur_ty, rec.ops.clone()));
            }
            _ => {
                let vid = *next_vid;
                *next_vid += 1;
                value_types.insert(vid, cur_ty);
                consts.insert(vid, ConstVal::Other(cur_ty));
            }
        }
    }
    Ok(())
}

fn parse_symtab_block(blk: &Block, names: &mut HashMap<usize, String>) {
    for rec in &blk.records {
        if rec.code == 1 && !rec.ops.is_empty() {
            let vid = rec.ops[0] as usize;
            let name = ops_to_string(&rec.ops[1..]);
            names.insert(vid, name);
        }
    }
}

fn parse_metadata_block(
    blk: &Block,
    md: &mut Vec<MdNode>,
    named: &mut HashMap<String, Vec<usize>>,
) -> Result<(), DxilError> {
    let mut pending_name: Option<String> = None;
    for rec in &blk.records {
        match rec.code {
            1 => {
                let s = if let Some(b) = &rec.blob {
                    String::from_utf8_lossy(b).into_owned()
                } else {
                    ops_to_string(&rec.ops)
                };
                md.push(MdNode::String(s));
            }
            2 => {
                let ty = rec.ops.first().copied().unwrap_or(0) as usize;
                let vid = rec.ops.get(1).copied().unwrap_or(0) as usize;
                md.push(MdNode::Value(ty, vid));
            }
            3 | 5 | 8 | 9 => {
                let elems = rec
                    .ops
                    .iter()
                    .map(|&v| if v == 0 { None } else { Some((v - 1) as usize) })
                    .collect();
                md.push(MdNode::Tuple(elems));
            }
            4 => {
                pending_name = Some(ops_to_string(&rec.ops));
            }
            6 | 11 => {} // KIND, ATTACHMENT do not allocate a metadata node slot
            10 => {
                if let Some(name) = pending_name.take() {
                    let ids = rec.ops.iter().map(|&v| v as usize).collect();
                    named.insert(name, ids);
                }
            }
            _ => {
                md.push(MdNode::Null);
            }
        }
    }
    Ok(())
}

fn resolve_rel_val(next_vid: usize, rel: u64) -> Result<usize, DxilError> {
    if rel <= next_vid as u64 {
        Ok(next_vid - rel as usize)
    } else if rel <= u32::MAX as u64 {
        // LLVM 3.7 bitcode encodes forward value references as 32-bit unsigned wrapping deltas
        // (e.g. `next_vid - fwd_vid` mod 2^32).
        Ok((next_vid as u32).wrapping_sub(rel as u32) as usize)
    } else {
        Err(DxilError::IrDecodeError(format!(
            "relative value id {rel} exceeds current value id {next_vid}"
        )))
    }
}

fn resolve_signed_rel_val(next_vid: usize, raw: u64) -> Result<usize, DxilError> {
    let delta = decode_signed_vbr(raw);
    let abs = (next_vid as i64).checked_sub(delta).ok_or_else(|| {
        DxilError::IrDecodeError(format!(
            "signed relative value delta {delta} overflowed next_vid {next_vid}"
        ))
    })?;
    if abs < 0 {
        return Err(DxilError::IrDecodeError(format!(
            "negative resolved PHI value id {abs}"
        )));
    }
    Ok(abs as usize)
}

fn read_val_or_fwd(
    ops: &[u64],
    pos: &mut usize,
    next_vid: usize,
    value_types: &mut HashMap<usize, usize>,
) -> Result<(usize, usize), DxilError> {
    let raw = *ops
        .get(*pos)
        .ok_or_else(|| DxilError::IrDecodeError("unexpected end of instruction operands".into()))?;
    *pos += 1;
    if (raw as usize) <= next_vid {
        let vid = next_vid - (raw as usize);
        let ty = value_types.get(&vid).copied().unwrap_or(0);
        Ok((vid, ty))
    } else {
        let fwd_ty = *ops.get(*pos).ok_or_else(|| {
            DxilError::IrDecodeError("forward value reference missing type id".into())
        })? as usize;
        *pos += 1;
        let vid = (next_vid as u32).wrapping_sub(raw as u32) as usize;
        value_types.insert(vid, fwd_ty);
        Ok((vid, fwd_ty))
    }
}

fn parse_function_block(
    blk: &Block,
    decl_idx: usize,
    decl: &FunctionDecl,
    types: &[LlvmType],
    global_consts: &HashMap<usize, ConstVal>,
    num_module_values: usize,
    mod_value_types: &HashMap<usize, usize>,
) -> Result<FunctionBody, DxilError> {
    let mut value_types = mod_value_types.clone();
    let mut local_consts = HashMap::new();
    let mut next_vid = num_module_values;

    let param_tys = match types.get(decl.fn_ty) {
        Some(LlvmType::Function { params, .. }) => params.clone(),
        _ => Vec::new(),
    };
    let mut param_value_ids = Vec::with_capacity(param_tys.len());
    for pty in param_tys {
        let vid = next_vid;
        next_vid += 1;
        value_types.insert(vid, pty);
        param_value_ids.push((vid, pty));
    }

    for sb in &blk.subblocks {
        if sb.id == BLOCK_CONSTANTS {
            parse_constants_block(sb, types, &mut next_vid, &mut value_types, &mut local_consts)?;
        }
    }

    let void_ty = types.iter().position(|t| *t == LlvmType::Void).unwrap_or(0);
    let i1_ty = types.iter().position(|t| *t == LlvmType::Int(1)).unwrap_or(0);

    let mut blocks: Vec<BasicBlock> = Vec::new();
    let mut cur_bb = 0usize;

    for rec in &blk.records {
        if rec.code == 1 {
            let num_bbs = rec.ops.first().copied().unwrap_or(1) as usize;
            if num_bbs == 0 || num_bbs > 65536 {
                return Err(DxilError::IrDecodeError(format!(
                    "invalid basic block count {num_bbs}"
                )));
            }
            blocks = (0..num_bbs)
                .map(|_| BasicBlock {
                    instructions: Vec::new(),
                })
                .collect();
            continue;
        }
        if blocks.is_empty() {
            blocks.push(BasicBlock {
                instructions: Vec::new(),
            });
        }
        if cur_bb >= blocks.len() {
            return Err(DxilError::IrDecodeError(format!(
                "instruction after final basic block {cur_bb} (len={})",
                blocks.len()
            )));
        }

        if rec.code == 32 || rec.code == 33 || rec.code == 35 {
            // FUNC_CODE_DEBUG_LOC2 / DEBUG_LOC_AGAIN / DEBUG_LOC
            continue;
        }
        let mut fn_ctx = FnDecodeCtx {
            types,
            global_consts,
            local_consts: &local_consts,
            void_ty,
            i1_ty,
            next_vid: &mut next_vid,
            value_types: &mut value_types,
        };
        let (inst, is_term) = decode_func_record(rec, &mut fn_ctx)?;
        blocks[cur_bb].instructions.push(inst);
        if is_term {
            cur_bb += 1;
        }
    }

    Ok(FunctionBody {
        decl_idx,
        param_value_ids,
        local_consts,
        value_types,
        blocks,
    })
}

struct FnDecodeCtx<'a> {
    types: &'a [LlvmType],
    global_consts: &'a HashMap<usize, ConstVal>,
    local_consts: &'a HashMap<usize, ConstVal>,
    void_ty: usize,
    i1_ty: usize,
    next_vid: &'a mut usize,
    value_types: &'a mut HashMap<usize, usize>,
}

fn decode_func_record(rec: &Record, ctx: &mut FnDecodeCtx<'_>) -> Result<(Inst, bool), DxilError> {
    let types = ctx.types;
    let global_consts = ctx.global_consts;
    let local_consts = ctx.local_consts;
    let void_ty = ctx.void_ty;
    let i1_ty = ctx.i1_ty;
    let next_vid = &mut *ctx.next_vid;
    let value_types = &mut *ctx.value_types;
    let ops = &rec.ops;
    let cur_vid = *next_vid;
    let mut pos = 0usize;

    match rec.code {
        // INST_BINOP = 2
        2 => {
            let (lhs, ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let rhs_raw = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("BINOP rhs".into()))?;
            pos += 1;
            let rhs = resolve_rel_val(cur_vid, rhs_raw)?;
            let op = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("BINOP op".into()))? as u32;
            let fast_math_flags = ops.get(pos + 1).copied().unwrap_or(0) as u32;
            *next_vid += 1;
            value_types.insert(cur_vid, ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty,
                    kind: InstKind::BinOp {
                        op,
                        lhs,
                        rhs,
                        fast_math_flags,
                    },
                },
                false,
            ))
        }
        // INST_CAST = 3
        3 => {
            let (src, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let dst_ty = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("CAST ty".into()))? as usize;
            let op = *ops.get(pos + 1).ok_or_else(|| DxilError::IrDecodeError("CAST op".into()))? as u32;
            *next_vid += 1;
            value_types.insert(cur_vid, dst_ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty: dst_ty,
                    kind: InstKind::Cast { op, src, dst_ty },
                },
                false,
            ))
        }
        // INST_GEP_OLD = 4, INST_INBOUNDS_GEP_OLD = 30, INST_GEP = 43
        4 | 30 | 43 => {
            let explicit_src_elem = if rec.code == 43 {
                // ops[0] = inbounds, ops[1] = src elem ty
                pos = 2;
                ops.get(1).map(|&v| v as usize)
            } else {
                None
            };
            let (ptr, ptr_ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let mut indices = Vec::new();
            while pos < ops.len() {
                let (idx_v, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
                indices.push(idx_v);
            }
            let res_ty = gep_result_type(
                types,
                global_consts,
                local_consts,
                ptr_ty,
                explicit_src_elem,
                &indices,
            );
            *next_vid += 1;
            value_types.insert(cur_vid, res_ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty: res_ty,
                    kind: InstKind::Gep { ptr, indices },
                },
                false,
            ))
        }
        // INST_SELECT = 5, INST_VSELECT = 29
        5 | 29 => {
            let (true_val, ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let false_raw = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("SELECT false".into()))?;
            pos += 1;
            let false_val = resolve_rel_val(cur_vid, false_raw)?;
            let (cond, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            *next_vid += 1;
            value_types.insert(cur_vid, ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty,
                    kind: InstKind::Select {
                        cond,
                        true_val,
                        false_val,
                    },
                },
                false,
            ))
        }
        // INST_EXTRACTELT = 6
        6 => {
            let (vec, vec_ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let (idx, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let elem_ty = match types.get(vec_ty) {
                Some(LlvmType::Vector { elem, .. }) => *elem,
                _ => vec_ty,
            };
            *next_vid += 1;
            value_types.insert(cur_vid, elem_ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty: elem_ty,
                    kind: InstKind::ExtractElem { vec, idx },
                },
                false,
            ))
        }
        // INST_INSERTELT = 7
        7 => {
            let (vec, vec_ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let val_raw = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("INSERTELT val".into()))?;
            pos += 1;
            let val = resolve_rel_val(cur_vid, val_raw)?;
            let (idx, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            *next_vid += 1;
            value_types.insert(cur_vid, vec_ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty: vec_ty,
                    kind: InstKind::InsertElem { vec, val, idx },
                },
                false,
            ))
        }
        // INST_SHUFFLEVEC = 8
        8 => {
            let (v0, ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let v1_raw = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("SHUFFLEVEC v1".into()))?;
            pos += 1;
            let v1 = resolve_rel_val(cur_vid, v1_raw)?;
            let (mask, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            *next_vid += 1;
            value_types.insert(cur_vid, ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty,
                    kind: InstKind::ShuffleVec { v0, v1, mask },
                },
                false,
            ))
        }
        // INST_RET = 10
        10 => {
            let val = if ops.is_empty() {
                None
            } else {
                let (v, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
                Some(v)
            };
            Ok((
                Inst {
                    value_id: None,
                    ty: void_ty,
                    kind: InstKind::Ret { val },
                },
                true,
            ))
        }
        // INST_BR = 11
        11 => {
            if ops.len() == 1 {
                Ok((
                    Inst {
                        value_id: None,
                        ty: void_ty,
                        kind: InstKind::Br {
                            target: ops[0] as usize,
                        },
                    },
                    true,
                ))
            } else if ops.len() >= 3 {
                let true_bb = ops[0] as usize;
                let false_bb = ops[1] as usize;
                let cond = resolve_rel_val(cur_vid, ops[2])?;
                Ok((
                    Inst {
                        value_id: None,
                        ty: void_ty,
                        kind: InstKind::CondBr {
                            cond,
                            true_bb,
                            false_bb,
                        },
                    },
                    true,
                ))
            } else {
                Err(DxilError::IrDecodeError("malformed BR instruction".into()))
            }
        }
        // INST_SWITCH = 12
        12 => {
            if ops.len() < 3 {
                return Err(DxilError::IrDecodeError("truncated SWITCH instruction".into()));
            }
            let cond = resolve_rel_val(cur_vid, ops[1])?;
            let default_bb = ops[2] as usize;
            let mut cases = Vec::new();
            let mut i = 3;
            while i + 1 < ops.len() {
                // In LLVM 3.7 standard switch, case values are absolute constant IDs
                cases.push((ops[i] as usize, ops[i + 1] as usize));
                i += 2;
            }
            Ok((
                Inst {
                    value_id: None,
                    ty: void_ty,
                    kind: InstKind::Switch {
                        cond,
                        default_bb,
                        cases,
                    },
                },
                true,
            ))
        }
        // INST_UNREACHABLE = 15
        15 => Ok((
            Inst {
                value_id: None,
                ty: void_ty,
                kind: InstKind::Unreachable,
            },
            true,
        )),
        // INST_PHI = 16
        16 => {
            if ops.is_empty() {
                return Err(DxilError::IrDecodeError("empty PHI instruction".into()));
            }
            let ty = ops[0] as usize;
            let mut incoming = Vec::new();
            let mut i = 1;
            while i + 1 < ops.len() {
                let vid = resolve_signed_rel_val(cur_vid, ops[i])?;
                let pred_bb = ops[i + 1] as usize;
                incoming.push((vid, pred_bb));
                i += 2;
            }
            *next_vid += 1;
            value_types.insert(cur_vid, ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty,
                    kind: InstKind::Phi { incoming },
                },
                false,
            ))
        }
        // INST_ALLOCA = 19
        19 => {
            if ops.len() < 4 {
                return Err(DxilError::IrDecodeError("truncated ALLOCA".into()));
            }
            let ty_op = ops[0] as usize;
            let count_val = ops[2] as usize;
            let align_flags = ops[3];
            let explicit_elem_ty = (align_flags & (1 << 6)) != 0;
            let (res_ty, elem_ty) = if explicit_elem_ty {
                (ty_op, ty_op)
            } else {
                let elem = match types.get(ty_op) {
                    Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                    _ => ty_op,
                };
                (ty_op, elem)
            };
            *next_vid += 1;
            value_types.insert(cur_vid, res_ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty: res_ty,
                    kind: InstKind::Alloca { elem_ty, count_val },
                },
                false,
            ))
        }
        // INST_LOAD = 20
        20 => {
            let (ptr, ptr_ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let res_ty = if ops.len().saturating_sub(pos) >= 3 {
                ops[pos] as usize
            } else {
                match types.get(ptr_ty) {
                    Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                    _ => ptr_ty,
                }
            };
            *next_vid += 1;
            value_types.insert(cur_vid, res_ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty: res_ty,
                    kind: InstKind::Load { ptr },
                },
                false,
            ))
        }
        // INST_STORE_OLD = 24
        24 => {
            let (ptr, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let val_raw = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("STORE_OLD val".into()))?;
            let val = resolve_rel_val(cur_vid, val_raw)?;
            Ok((
                Inst {
                    value_id: None,
                    ty: void_ty,
                    kind: InstKind::Store { ptr, val },
                },
                false,
            ))
        }
        // INST_STORE = 44
        44 => {
            let (ptr, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let (val, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            Ok((
                Inst {
                    value_id: None,
                    ty: void_ty,
                    kind: InstKind::Store { ptr, val },
                },
                false,
            ))
        }
        // INST_EXTRACTVAL = 26
        26 => {
            let (agg, agg_ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let indices: Vec<u32> = ops[pos..].iter().map(|&v| v as u32).collect();
            let mut res_ty = agg_ty;
            for &idx in &indices {
                res_ty = match types.get(res_ty) {
                    Some(LlvmType::Struct { fields, .. }) => {
                        fields.get(idx as usize).copied().unwrap_or(res_ty)
                    }
                    Some(LlvmType::Array { elem, .. }) => *elem,
                    _ => res_ty,
                };
            }
            *next_vid += 1;
            value_types.insert(cur_vid, res_ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty: res_ty,
                    kind: InstKind::ExtractVal { agg, indices },
                },
                false,
            ))
        }
        // INST_INSERTVAL = 27
        27 => {
            let (agg, agg_ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let (val, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let indices: Vec<u32> = ops[pos..].iter().map(|&v| v as u32).collect();
            *next_vid += 1;
            value_types.insert(cur_vid, agg_ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty: agg_ty,
                    kind: InstKind::InsertVal { agg, val, indices },
                },
                false,
            ))
        }
        // INST_CMP = 9, INST_CMP2 = 28
        9 | 28 => {
            let (lhs, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let rhs_raw = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("CMP2 rhs".into()))?;
            pos += 1;
            let rhs = resolve_rel_val(cur_vid, rhs_raw)?;
            let pred = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("CMP2 pred".into()))? as u32;
            *next_vid += 1;
            value_types.insert(cur_vid, i1_ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty: i1_ty,
                    kind: InstKind::Cmp { pred, lhs, rhs },
                },
                false,
            ))
        }
        // INST_CALL = 34
        34 => {
            if ops.len() < 3 {
                return Err(DxilError::IrDecodeError("truncated CALL instruction".into()));
            }
            let cc_flags = ops[1];
            let has_explicit_fn_ty = (cc_flags & (1 << 15)) != 0;
            pos = 2;
            let explicit_fn_ty = if has_explicit_fn_ty {
                let t = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("CALL fn_ty".into()))? as usize;
                pos += 1;
                Some(t)
            } else {
                None
            };
            let (callee, callee_ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let fn_ty_id = explicit_fn_ty.unwrap_or_else(|| match types.get(callee_ty) {
                Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                _ => callee_ty,
            });
            let (ret_ty, param_tys) = match types.get(fn_ty_id) {
                Some(LlvmType::Function { ret, params, .. }) => (*ret, params.clone()),
                _ => (void_ty, Vec::new()),
            };
            let mut args = Vec::new();
            let mut arg_i = 0usize;
            while pos < ops.len() {
                if let Some(&pt) = param_tys.get(arg_i) {
                    let is_meta = types.get(pt).is_some_and(|t| *t == LlvmType::Metadata);
                    if is_meta {
                        args.push(ops[pos] as usize);
                        pos += 1;
                    } else {
                        let raw = ops[pos];
                        pos += 1;
                        let av = resolve_rel_val(cur_vid, raw)?;
                        value_types.entry(av).or_insert(pt);
                        args.push(av);
                    }
                } else {
                    let (av, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
                    args.push(av);
                }
                arg_i += 1;
            }
            let is_void = types.get(ret_ty) == Some(&LlvmType::Void);
            let vid = if is_void {
                None
            } else {
                *next_vid += 1;
                value_types.insert(cur_vid, ret_ty);
                Some(cur_vid)
            };
            Ok((
                Inst {
                    value_id: vid,
                    ty: ret_ty,
                    kind: InstKind::Call { callee, args },
                },
                false,
            ))
        }
        // INST_FENCE = 36
        36 => Ok((
            Inst {
                value_id: None,
                ty: void_ty,
                kind: InstKind::Fence,
            },
            false,
        )),
        // INST_CMPXCHG_OLD = 37, INST_CMPXCHG = 46
        37 | 46 => {
            let (ptr, ptr_ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let (cmp, cmp_ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let new_raw = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("CMPXCHG new".into()))?;
            let new_val = resolve_rel_val(cur_vid, new_raw)?;
            let res_ty = match types.get(ptr_ty) {
                Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                _ => cmp_ty,
            };
            *next_vid += 1;
            value_types.insert(cur_vid, res_ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty: res_ty,
                    kind: InstKind::CmpXchg { ptr, cmp, new_val },
                },
                false,
            ))
        }
        // INST_ATOMICRMW = 38
        38 => {
            let (ptr, ptr_ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let val_raw = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("ATOMICRMW val".into()))?;
            pos += 1;
            let val = resolve_rel_val(cur_vid, val_raw)?;
            let op = *ops.get(pos).ok_or_else(|| DxilError::IrDecodeError("ATOMICRMW op".into()))? as u32;
            let res_ty = match types.get(ptr_ty) {
                Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                _ => 0,
            };
            *next_vid += 1;
            value_types.insert(cur_vid, res_ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty: res_ty,
                    kind: InstKind::AtomicRmw { op, ptr, val },
                },
                false,
            ))
        }
        // INST_LOADATOMIC = 40
        40 => {
            let (ptr, ptr_ty) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let res_ty = match types.get(ptr_ty) {
                Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                _ => 0,
            };
            *next_vid += 1;
            value_types.insert(cur_vid, res_ty);
            Ok((
                Inst {
                    value_id: Some(cur_vid),
                    ty: res_ty,
                    kind: InstKind::Load { ptr },
                },
                false,
            ))
        }
        // INST_STOREATOMIC = 41
        41 => {
            let (ptr, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            let (val, _) = read_val_or_fwd(ops, &mut pos, cur_vid, value_types)?;
            Ok((
                Inst {
                    value_id: None,
                    ty: void_ty,
                    kind: InstKind::Store { ptr, val },
                },
                false,
            ))
        }
        other => Err(DxilError::UnsupportedOp(format!(
            "LLVM 3.7 function record code {other}"
        ))),
    }
}

fn gep_result_type(
    types: &[LlvmType],
    global_consts: &HashMap<usize, ConstVal>,
    local_consts: &HashMap<usize, ConstVal>,
    ptr_ty: usize,
    explicit_src_elem: Option<usize>,
    indices: &[usize],
) -> usize {
    let (mut cur_elem, addr_space) = match types.get(ptr_ty) {
        Some(LlvmType::Pointer {
            pointee,
            addr_space,
        }) => (explicit_src_elem.unwrap_or(*pointee), *addr_space),
        _ => (explicit_src_elem.unwrap_or(ptr_ty), 0),
    };
    for &idx_vid in indices.iter().skip(1) {
        cur_elem = match types.get(cur_elem) {
            Some(LlvmType::Array { elem, .. }) | Some(LlvmType::Vector { elem, .. }) => *elem,
            Some(LlvmType::Struct { fields, .. }) => {
                let cv = local_consts
                    .get(&idx_vid)
                    .or_else(|| global_consts.get(&idx_vid));
                let field_i = match cv {
                    Some(ConstVal::Int(_, v)) => *v as usize,
                    Some(ConstVal::Null(_)) => 0,
                    _ => 0,
                };
                fields.get(field_i).copied().unwrap_or(cur_elem)
            }
            _ => cur_elem,
        };
    }
    types
        .iter()
        .position(|t| {
            matches!(
                t,
                LlvmType::Pointer { pointee, addr_space: as_ }
                if *pointee == cur_elem && *as_ == addr_space
            )
        })
        .or_else(|| {
            types.iter().position(|t| {
                matches!(t, LlvmType::Pointer { pointee, .. } if *pointee == cur_elem)
            })
        })
        .unwrap_or(cur_elem)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_relative_value_ids_wrap_in_32_bits() {
        // Real-world LLVM 3.7 bitcode delta observed in SM6.6 shaders:
        // 4294967017 == (-279i32) as u32 -> 444 + 279 == 723
        assert_eq!(resolve_rel_val(444, 4_294_967_017).unwrap(), 723);
        assert_eq!(resolve_rel_val(444, 4_294_967_251).unwrap(), 489);
        assert_eq!(resolve_rel_val(242, 4_294_963_903).unwrap(), 3635);
        assert_eq!(resolve_rel_val(444, 4).unwrap(), 440);
        assert!(resolve_rel_val(444, u32::MAX as u64 + 1).is_err());

        let mut vtypes = HashMap::new();
        let mut pos = 0;
        let ops = [4_294_967_017u64, 7u64];
        let (vid, ty) = read_val_or_fwd(&ops, &mut pos, 444, &mut vtypes).unwrap();
        assert_eq!((vid, ty), (723, 7));
        assert_eq!(vtypes.get(&723).copied(), Some(7));
    }
}
