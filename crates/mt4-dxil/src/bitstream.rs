//! Bounds-checked LLVM 3.7 bitcode bitstream reader.

use std::collections::HashMap;

use crate::DxilError;

pub const BLOCK_BLOCKINFO: u32 = 0;
pub const BLOCK_MODULE: u32 = 8;
pub const BLOCK_PARAMATTR: u32 = 9;
pub const BLOCK_PARAMATTR_GROUP: u32 = 10;
pub const BLOCK_CONSTANTS: u32 = 11;
pub const BLOCK_FUNCTION: u32 = 12;
pub const BLOCK_VALUE_SYMTAB: u32 = 14;
pub const BLOCK_METADATA: u32 = 15;
pub const BLOCK_METADATA_ATTACHMENT: u32 = 16;
pub const BLOCK_TYPE: u32 = 17;
pub const BLOCK_USELIST: u32 = 18;

const ABBREV_END_BLOCK: u32 = 0;
const ABBREV_ENTER_SUBBLOCK: u32 = 1;
const ABBREV_DEFINE_ABBREV: u32 = 2;
const ABBREV_UNABBREV_RECORD: u32 = 3;

const BLOCKINFO_SETBID: u32 = 1;

const MAX_NESTING_DEPTH: usize = 32;
const MAX_RECORD_OPS: usize = 65_536;
const MAX_TOTAL_OPS: usize = 2_000_000;
const MAX_ABBREVS_PER_BLOCK: usize = 4_096;

#[derive(Clone, Debug)]
pub enum AbbrevOp {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array(Box<AbbrevOp>),
    Char6,
    Blob,
}

#[derive(Clone, Debug)]
pub struct Record {
    pub code: u32,
    pub ops: Vec<u64>,
    pub blob: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct Block {
    pub id: u32,
    pub records: Vec<Record>,
    pub subblocks: Vec<Block>,
}

struct BitCursor<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> BitCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            total_bits: data.len().saturating_mul(8),
        }
    }

    fn read_bits(&mut self, width: u32) -> Result<u64, DxilError> {
        if width == 0 {
            return Ok(0);
        }
        if width > 64 {
            return Err(DxilError::BitstreamError(format!(
                "invalid bit width {width}"
            )));
        }
        let w = width as usize;
        if self.bit_pos.checked_add(w).is_none_or(|e| e > self.total_bits) {
            return Err(DxilError::BitstreamError(format!(
                "unexpected EOF reading {width} bits at bit {}",
                self.bit_pos
            )));
        }
        let mut out = 0u64;
        let mut shift = 0usize;
        let mut rem = w;
        while rem > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let take = rem.min(8 - bit_off);
            let mask = ((1u16 << take) - 1) as u8;
            let chunk = ((self.data[byte_idx] >> bit_off) & mask) as u64;
            out |= chunk << shift;
            self.bit_pos += take;
            shift += take;
            rem -= take;
        }
        Ok(out)
    }

    fn read_vbr(&mut self, width: u32) -> Result<u64, DxilError> {
        if !(2..=32).contains(&width) {
            return Err(DxilError::BitstreamError(format!(
                "invalid VBR width {width}"
            )));
        }
        let val_bits = width - 1;
        let val_mask = (1u64 << val_bits) - 1;
        let cont_bit = 1u64 << val_bits;
        let mut res = 0u64;
        let mut shift = 0u32;
        for _ in 0..16 {
            let chunk = self.read_bits(width)?;
            let piece = chunk & val_mask;
            if shift < 64 {
                res |= piece.wrapping_shl(shift);
            }
            if (chunk & cont_bit) == 0 {
                return Ok(res);
            }
            shift = shift.saturating_add(val_bits);
        }
        Err(DxilError::BitstreamError("VBR integer exceeded 16 chunks".into()))
    }

    fn align32(&mut self) -> Result<(), DxilError> {
        let rem = self.bit_pos & 31;
        if rem != 0 {
            let skip = 32 - rem;
            if self.bit_pos.checked_add(skip).is_none_or(|e| e > self.total_bits) {
                return Err(DxilError::BitstreamError("EOF during 32-bit alignment".into()));
            }
            self.bit_pos += skip;
        }
        Ok(())
    }

    fn read_bytes_aligned(&mut self, count: usize) -> Result<Vec<u8>, DxilError> {
        self.align32()?;
        let byte_start = self.bit_pos >> 3;
        let byte_end = byte_start
            .checked_add(count)
            .ok_or_else(|| DxilError::BitstreamError("blob length overflow".into()))?;
        if byte_end > self.data.len() {
            return Err(DxilError::BitstreamError(format!(
                "blob [{byte_start}..{byte_end}) exceeds bitcode size {}",
                self.data.len()
            )));
        }
        let out = self.data[byte_start..byte_end].to_vec();
        self.bit_pos = byte_end * 8;
        self.align32()?;
        Ok(out)
    }
}

fn decode_char6(v: u64) -> u64 {
    match v as u8 {
        0..=25 => (b'a' + (v as u8)) as u64,
        26..=51 => (b'A' + (v as u8) - 26) as u64,
        52..=61 => (b'0' + (v as u8) - 52) as u64,
        62 => b'.' as u64,
        _ => b'_' as u64,
    }
}

fn parse_abbrev_def(cur: &mut BitCursor<'_>) -> Result<Vec<AbbrevOp>, DxilError> {
    let num_ops = cur.read_vbr(5)? as usize;
    if num_ops == 0 || num_ops > 1024 {
        return Err(DxilError::BitstreamError(format!(
            "invalid abbrev operand count {num_ops}"
        )));
    }
    let mut ops = Vec::with_capacity(num_ops);
    let mut i = 0;
    while i < num_ops {
        ops.push(parse_one_abbrev_op(cur, &mut i, num_ops)?);
    }
    Ok(ops)
}

fn parse_one_abbrev_op(
    cur: &mut BitCursor<'_>,
    i: &mut usize,
    num_ops: usize,
) -> Result<AbbrevOp, DxilError> {
    *i += 1;
    let is_lit = cur.read_bits(1)? != 0;
    if is_lit {
        return Ok(AbbrevOp::Literal(cur.read_vbr(8)?));
    }
    let enc = cur.read_bits(3)?;
    match enc {
        1 => {
            let w = cur.read_vbr(5)? as u32;
            if w > 64 {
                return Err(DxilError::BitstreamError(format!(
                    "fixed abbrev width {w} > 64"
                )));
            }
            Ok(AbbrevOp::Fixed(w))
        }
        2 => {
            let w = cur.read_vbr(5)? as u32;
            if !(2..=32).contains(&w) {
                return Err(DxilError::BitstreamError(format!(
                    "VBR abbrev width {w} out of range"
                )));
            }
            Ok(AbbrevOp::Vbr(w))
        }
        3 => {
            if *i >= num_ops {
                return Err(DxilError::BitstreamError(
                    "array abbrev missing element encoding".into(),
                ));
            }
            let elem = parse_one_abbrev_op(cur, i, num_ops)?;
            Ok(AbbrevOp::Array(Box::new(elem)))
        }
        4 => Ok(AbbrevOp::Char6),
        5 => Ok(AbbrevOp::Blob),
        other => Err(DxilError::BitstreamError(format!(
            "unknown abbrev encoding {other}"
        ))),
    }
}

fn eval_abbrev_scalar(cur: &mut BitCursor<'_>, op: &AbbrevOp) -> Result<u64, DxilError> {
    match op {
        AbbrevOp::Literal(v) => Ok(*v),
        AbbrevOp::Fixed(w) => cur.read_bits(*w),
        AbbrevOp::Vbr(w) => cur.read_vbr(*w),
        AbbrevOp::Char6 => Ok(decode_char6(cur.read_bits(6)?)),
        _ => Err(DxilError::BitstreamError(
            "nested Array/Blob inside Array abbrev".into(),
        )),
    }
}

fn read_abbrev_record(
    cur: &mut BitCursor<'_>,
    abbrev: &[AbbrevOp],
    total_ops: &mut usize,
) -> Result<Record, DxilError> {
    if abbrev.is_empty() {
        return Err(DxilError::BitstreamError("empty abbrev".into()));
    }
    let code = eval_abbrev_scalar(cur, &abbrev[0])? as u32;
    let mut ops = Vec::new();
    let mut blob = None;

    for aop in &abbrev[1..] {
        match aop {
            AbbrevOp::Array(elem) => {
                if matches!(elem.as_ref(), AbbrevOp::Literal(_) | AbbrevOp::Fixed(0)) {
                    return Err(DxilError::BitstreamError(
                        "zero-bit array element encoding rejected".into(),
                    ));
                }
                let len = cur.read_vbr(6)? as usize;
                if ops.len().saturating_add(len) > MAX_RECORD_OPS {
                    return Err(DxilError::BitstreamError("array record exceeds limit".into()));
                }
                if total_ops.saturating_add(len) > MAX_TOTAL_OPS {
                    return Err(DxilError::BitstreamError(
                        "bitstream total operand budget exceeded".into(),
                    ));
                }
                *total_ops += len;
                ops.reserve(len);
                for _ in 0..len {
                    ops.push(eval_abbrev_scalar(cur, elem)?);
                }
            }
            AbbrevOp::Blob => {
                let len = cur.read_vbr(6)? as usize;
                blob = Some(cur.read_bytes_aligned(len)?);
            }
            scalar => {
                if ops.len() >= MAX_RECORD_OPS {
                    return Err(DxilError::BitstreamError("record exceeds op limit".into()));
                }
                if *total_ops >= MAX_TOTAL_OPS {
                    return Err(DxilError::BitstreamError(
                        "bitstream total operand budget exceeded".into(),
                    ));
                }
                *total_ops += 1;
                ops.push(eval_abbrev_scalar(cur, scalar)?);
            }
        }
    }
    Ok(Record { code, ops, blob })
}

fn parse_block(
    cur: &mut BitCursor<'_>,
    block_id: u32,
    abbrev_width: u32,
    end_bit: usize,
    blockinfo: &mut HashMap<u32, Vec<Vec<AbbrevOp>>>,
    total_ops: &mut usize,
    depth: usize,
) -> Result<Block, DxilError> {
    if depth > MAX_NESTING_DEPTH {
        return Err(DxilError::BitstreamError("bitstream nesting too deep".into()));
    }
    if !(2..=32).contains(&abbrev_width) {
        return Err(DxilError::BitstreamError(format!(
            "invalid block abbrev width {abbrev_width}"
        )));
    }

    let mut local_abbrevs: Vec<Vec<AbbrevOp>> = blockinfo
        .get(&block_id)
        .cloned()
        .unwrap_or_default();
    let mut records = Vec::new();
    let mut subblocks = Vec::new();
    let mut current_bi_bid: Option<u32> = None;

    while cur.bit_pos < end_bit {
        let abbrev_id = cur.read_bits(abbrev_width)? as u32;
        match abbrev_id {
            ABBREV_END_BLOCK => {
                cur.align32()?;
                return Ok(Block {
                    id: block_id,
                    records,
                    subblocks,
                });
            }
            ABBREV_ENTER_SUBBLOCK => {
                let sub_id = cur.read_vbr(8)? as u32;
                let sub_aw = cur.read_vbr(4)? as u32;
                cur.align32()?;
                let len_words = cur.read_bits(32)? as usize;
                let sub_end = cur
                    .bit_pos
                    .checked_add(len_words.saturating_mul(32))
                    .ok_or_else(|| DxilError::BitstreamError("subblock length overflow".into()))?;
                if sub_end > end_bit {
                    return Err(DxilError::BitstreamError(format!(
                        "subblock {sub_id} end {sub_end} exceeds parent end {end_bit}"
                    )));
                }
                let sub = parse_block(cur, sub_id, sub_aw, sub_end, blockinfo, total_ops, depth + 1)?;
                cur.bit_pos = sub_end;
                if sub_id != BLOCK_BLOCKINFO {
                    subblocks.push(sub);
                }
            }
            ABBREV_DEFINE_ABBREV => {
                let def = parse_abbrev_def(cur)?;
                if block_id == BLOCK_BLOCKINFO {
                    if let Some(bid) = current_bi_bid {
                        let list = blockinfo.entry(bid).or_default();
                        if list.len() >= MAX_ABBREVS_PER_BLOCK {
                            return Err(DxilError::BitstreamError("too many BLOCKINFO abbrevs".into()));
                        }
                        list.push(def);
                    }
                } else {
                    if local_abbrevs.len() >= MAX_ABBREVS_PER_BLOCK {
                        return Err(DxilError::BitstreamError("too many local abbrevs".into()));
                    }
                    local_abbrevs.push(def);
                }
            }
            ABBREV_UNABBREV_RECORD => {
                let code = cur.read_vbr(6)? as u32;
                let num_ops = cur.read_vbr(6)? as usize;
                if num_ops > MAX_RECORD_OPS {
                    return Err(DxilError::BitstreamError(
                        "unabbreviated record exceeds op limit".into(),
                    ));
                }
                if total_ops.saturating_add(num_ops) > MAX_TOTAL_OPS {
                    return Err(DxilError::BitstreamError(
                        "bitstream total operand budget exceeded".into(),
                    ));
                }
                *total_ops += num_ops;
                let mut ops = Vec::with_capacity(num_ops);
                for _ in 0..num_ops {
                    ops.push(cur.read_vbr(6)?);
                }
                if block_id == BLOCK_BLOCKINFO {
                    if code == BLOCKINFO_SETBID {
                        current_bi_bid = ops.first().map(|&v| v as u32);
                    }
                } else {
                    records.push(Record {
                        code,
                        ops,
                        blob: None,
                    });
                }
            }
            custom => {
                let idx = (custom - 4) as usize;
                let abbrev = local_abbrevs.get(idx).ok_or_else(|| {
                    DxilError::BitstreamError(format!(
                        "undefined abbrev id {custom} in block {block_id} (have {})",
                        local_abbrevs.len()
                    ))
                })?;
                let rec = read_abbrev_record(cur, abbrev, total_ops)?;
                if block_id != BLOCK_BLOCKINFO {
                    records.push(rec);
                }
            }
        }
    }

    Err(DxilError::BitstreamError(format!(
        "block {block_id} reached end without END_BLOCK"
    )))
}

/// Parses raw LLVM 3.7 bitcode (`BC\xc0\xde` or `0x0B17C0DE` wrapper) into its root `MODULE` block.
pub fn parse_bitcode_module(bytes: &[u8]) -> Result<Block, DxilError> {
    let slice = if bytes.len() >= 20 && bytes[0..4] == [0xDE, 0xC0, 0x17, 0x0B] {
        let off = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let size = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let end = off
            .checked_add(size)
            .ok_or_else(|| DxilError::BitstreamError("wrapper bitcode slice overflow".into()))?;
        bytes
            .get(off..end)
            .ok_or_else(|| DxilError::BitstreamError("wrapper bitcode slice out of bounds".into()))?
    } else {
        bytes
    };

    if slice.len() < 4 || &slice[0..4] != b"BC\xc0\xde" {
        return Err(DxilError::BitstreamError(
            "missing LLVM bitcode magic BC\\xc0\\xde".into(),
        ));
    }

    let mut cur = BitCursor::new(slice);
    let _ = cur.read_bits(32)?;
    let mut blockinfo: HashMap<u32, Vec<Vec<AbbrevOp>>> = HashMap::new();
    let mut total_ops = 0usize;

    while cur.bit_pos < cur.total_bits {
        let code = cur.read_bits(2)? as u32;
        if code != ABBREV_ENTER_SUBBLOCK {
            return Err(DxilError::BitstreamError(format!(
                "expected top-level ENTER_SUBBLOCK, got {code}"
            )));
        }
        let bid = cur.read_vbr(8)? as u32;
        let aw = cur.read_vbr(4)? as u32;
        cur.align32()?;
        let len_words = cur.read_bits(32)? as usize;
        let sub_end = cur
            .bit_pos
            .checked_add(len_words.saturating_mul(32))
            .ok_or_else(|| DxilError::BitstreamError("top-level block overflow".into()))?;
        if sub_end > cur.total_bits {
            return Err(DxilError::BitstreamError(
                "top-level block exceeds bitcode buffer".into(),
            ));
        }
        let blk = parse_block(&mut cur, bid, aw, sub_end, &mut blockinfo, &mut total_ops, 0)?;
        cur.bit_pos = sub_end;
        if bid == BLOCK_MODULE {
            return Ok(blk);
        }
    }

    Err(DxilError::BitstreamError(
        "LLVM bitcode missing MODULE_BLOCK".into(),
    ))
}
