//! Structured CFG analysis and region decomposition for pure-Rust DXIL codegen.
//!
//! Replaces the flat whole-function `while (true) { switch (_bb) { ... } }` state machine
//! with nested `if`/`else`/`while (true)` regions so Apple's Metal LLVM backend does not
//! hit super-linear compile times or crash `MTLCompilerService` on large shaders (e.g.
//! Godot 4.8 `Forward+` clustered PBR uber-shaders).
//!
//! Any irreducible, multi-entry, or multi-merge subgraph falls back cleanly to a tiny
//! scoped `Dispatch` loop covering only that subgraph, guaranteeing exact semantics for
//! arbitrary LLVM 3.7 CFGs while emitting each reachable basic block at most once.

use std::collections::{BTreeSet, HashMap, HashSet};

/// Structured region tree produced from a function CFG.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Region {
    /// Emit block `bb` and handle its terminator according to `cont_to`/`exits`.
    /// `if_branch` holds pre-decomposed branch regions when `bb` has 2 distinct successors
    /// inside the remaining allowed set.
    Block {
        bb: usize,
        /// Optional structured branch continuations (used for `CondBr`).
        branch: Option<Box<BranchPlan>>,
        /// Optional linear continuation after `Br` or a single-exit `CondBr`.
        next: Option<Box<Region>>,
    },
    /// Natural loop headed by `header`: `while (true) { body }`, followed by `after`
    /// dispatching over `exits`.
    Loop {
        header: usize,
        body: Box<Region>,
        /// Distinct exit targets leaving the loop (sorted).
        exits: Vec<usize>,
        /// Continuation executed after exiting the loop when `exits` is non-empty.
        after: LoopAfter,
    },
    /// Scoped state-machine fallback for irreducible / multi-entry / multi-merge regions.
    Dispatch {
        entry: usize,
        blocks: Vec<usize>,
        /// Distinct targets exiting `blocks` (sorted).
        exits: Vec<usize>,
        /// Continuation executed after exiting the dispatch loop.
        after: LoopAfter,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LoopAfter {
    /// Loop has no exits (infinite loop or only returns).
    None,
    /// Single exit target handled directly (`ExitKind::Outer` means jump to enclosing
    /// loop/merge; `ExitKind::Region` executes inline right after the loop).
    Single {
        target: usize,
        region: Option<Box<Region>>,
    },
    /// Multiple exits dispatched on the loop's exit variable.
    Switch {
        /// `(exit_target, Option<solo_region>)` for each exit target.
        arms: Vec<(usize, Option<Region>)>,
        /// Shared continuation entered after the `switch` arms fall out.
        shared: Option<Box<Region>>,
        /// Merge targets that set the shared-merge variable when `shared_entries.len() > 1`.
        shared_entries: Vec<usize>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BranchPlan {
    pub true_target: usize,
    pub false_target: usize,
    pub true_region: Option<Box<Region>>,
    pub false_region: Option<Box<Region>>,
    /// Merge entries reached from both arms (0 = none, 1 = direct inline, >1 = Dispatch).
    pub merge_entries: Vec<usize>,
    pub merge_region: Option<Box<Region>>,
}

/// Structurize a CFG given deduplicated successor lists `succs[bb]`, starting at block `0`.
pub fn structurize(succs: &[Vec<usize>]) -> Option<Region> {
    if succs.is_empty() {
        return None;
    }
    let allowed: BTreeSet<usize> = reachable(&[0], succs, &(0..succs.len()).collect()).into_iter().collect();
    if allowed.is_empty() {
        return None;
    }
    let outer = BTreeSet::new();
    build_region(succs, &[0], &allowed, None, &outer)
}

fn reachable(entries: &[usize], succs: &[Vec<usize>], allowed: &HashSet<usize>) -> HashSet<usize> {
    let mut vis = HashSet::new();
    let mut stk = Vec::new();
    for &e in entries {
        if allowed.contains(&e) && vis.insert(e) {
            stk.push(e);
        }
    }
    while let Some(u) = stk.pop() {
        if let Some(sc) = succs.get(u) {
            for &v in sc {
                if allowed.contains(&v) && vis.insert(v) {
                    stk.push(v);
                }
            }
        }
    }
    vis
}

fn reachable_bt(entries: &[usize], succs: &[Vec<usize>], allowed: &BTreeSet<usize>) -> BTreeSet<usize> {
    let mut vis = BTreeSet::new();
    let mut stk = Vec::new();
    for &e in entries {
        if allowed.contains(&e) && vis.insert(e) {
            stk.push(e);
        }
    }
    while let Some(u) = stk.pop() {
        if let Some(sc) = succs.get(u) {
            for &v in sc {
                if allowed.contains(&v) && vis.insert(v) {
                    stk.push(v);
                }
            }
        }
    }
    vis
}

fn can_reach_self(start: usize, succs: &[Vec<usize>], allowed: &BTreeSet<usize>) -> bool {
    let mut vis = HashSet::new();
    let mut stk = Vec::new();
    if let Some(sc) = succs.get(start) {
        for &t in sc {
            if t == start {
                return true;
            }
            if allowed.contains(&t) && vis.insert(t) {
                stk.push(t);
            }
        }
    }
    while let Some(u) = stk.pop() {
        if let Some(sc) = succs.get(u) {
            for &v in sc {
                if v == start {
                    return true;
                }
                if allowed.contains(&v) && vis.insert(v) {
                    stk.push(v);
                }
            }
        }
    }
    false
}

fn natural_loop_nodes(
    header: usize,
    succs: &[Vec<usize>],
    allowed: &BTreeSet<usize>,
) -> BTreeSet<usize> {
    let mut rpreds: HashMap<usize, Vec<usize>> = HashMap::new();
    for &b in allowed {
        if let Some(sc) = succs.get(b) {
            for &t in sc {
                if allowed.contains(&t) {
                    rpreds.entry(t).or_default().push(b);
                }
            }
        }
    }
    let mut nodes = BTreeSet::new();
    nodes.insert(header);
    let mut stk = Vec::new();
    if let Some(ps) = rpreds.get(&header) {
        for &p in ps {
            if p != header && nodes.insert(p) {
                stk.push(p);
            }
        }
    }
    while let Some(x) = stk.pop() {
        if let Some(ps) = rpreds.get(&x) {
            for &p in ps {
                if nodes.insert(p) {
                    stk.push(p);
                }
            }
        }
    }
    nodes
}

fn collect_exits(
    nodes: &BTreeSet<usize>,
    succs: &[Vec<usize>],
    next_allowed: &BTreeSet<usize>,
    outer_targets: &BTreeSet<usize>,
) -> (Vec<usize>, Vec<usize>) {
    let mut next_entries = BTreeSet::new();
    let mut all_exits = BTreeSet::new();
    for &b in nodes {
        if let Some(sc) = succs.get(b) {
            for &t in sc {
                if !nodes.contains(&t) {
                    if next_allowed.contains(&t) {
                        next_entries.insert(t);
                        all_exits.insert(t);
                    } else if outer_targets.contains(&t) {
                        all_exits.insert(t);
                    }
                }
            }
        }
    }
    (
        next_entries.into_iter().collect(),
        all_exits.into_iter().collect(),
    )
}

fn build_after(
    succs: &[Vec<usize>],
    next_entries: &[usize],
    all_exits: &[usize],
    next_allowed: &BTreeSet<usize>,
    cont_to: Option<usize>,
    outer_targets: &BTreeSet<usize>,
) -> LoopAfter {
    if all_exits.is_empty() {
        return LoopAfter::None;
    }
    if all_exits.len() == 1 {
        let target = all_exits[0];
        let region = if next_allowed.contains(&target) {
            build_region(succs, &[target], next_allowed, cont_to, outer_targets).map(Box::new)
        } else {
            None
        };
        return LoopAfter::Single { target, region };
    }
    if next_entries.is_empty() {
        // Every exit jumps directly to an outer target; arms just forward there.
        let arms = all_exits.iter().map(|&ex| (ex, None)).collect();
        return LoopAfter::Switch {
            arms,
            shared: None,
            shared_entries: Vec::new(),
        };
    }
    if next_entries.len() == 1 {
        // 1 local continuation + >=1 outer jumps.
        let ne = next_entries[0];
        let mut arms = Vec::with_capacity(all_exits.len());
        for &ex in all_exits {
            if ex == ne {
                let r = build_region(succs, &[ex], next_allowed, cont_to, outer_targets);
                arms.push((ex, r));
            } else {
                arms.push((ex, None));
            }
        }
        return LoopAfter::Switch {
            arms,
            shared: None,
            shared_entries: Vec::new(),
        };
    }

    // Multiple local continuations: split solo regions vs shared tail.
    let reach_map: HashMap<usize, BTreeSet<usize>> = next_entries
        .iter()
        .map(|&ex| (ex, reachable_bt(&[ex], succs, next_allowed)))
        .collect();
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for set in reach_map.values() {
        for &n in set {
            *counts.entry(n).or_insert(0) += 1;
        }
    }
    let shared: BTreeSet<usize> = counts
        .into_iter()
        .filter_map(|(n, c)| if c >= 2 { Some(n) } else { None })
        .collect();
    let mut shared_entries_set = BTreeSet::new();
    for &ex in next_entries {
        if shared.contains(&ex) {
            shared_entries_set.insert(ex);
        }
        for &b in &reach_map[&ex] {
            if !shared.contains(&b) {
                if let Some(sc) = succs.get(b) {
                    for &t in sc {
                        if shared.contains(&t) {
                            shared_entries_set.insert(t);
                        }
                    }
                }
            }
        }
    }
    let shared_entries: Vec<usize> = shared_entries_set.into_iter().collect();

    let mut arm_outer = outer_targets.clone();
    arm_outer.extend(&shared_entries);
    let mut arms = Vec::with_capacity(all_exits.len());
    for &ex in all_exits {
        if !next_allowed.contains(&ex) || shared.contains(&ex) {
            arms.push((ex, None));
        } else {
            let solo: BTreeSet<usize> = reach_map[&ex].difference(&shared).copied().collect();
            let r = build_region(succs, &[ex], &solo, cont_to, &arm_outer);
            arms.push((ex, r));
        }
    }
    let shared_region = if !shared_entries.is_empty() {
        if shared_entries.len() == 1 {
            build_region(succs, &shared_entries, &shared, cont_to, outer_targets).map(Box::new)
        } else {
            let mut blocks: Vec<usize> = shared.iter().copied().collect();
            blocks.sort_unstable();
            let (sne, sae) = collect_exits(&shared, succs, &BTreeSet::new(), outer_targets);
            let after = build_after(succs, &sne, &sae, &BTreeSet::new(), cont_to, outer_targets);
            Some(Box::new(Region::Dispatch {
                entry: shared_entries[0],
                blocks,
                exits: sae,
                after,
            }))
        }
    } else {
        None
    };

    LoopAfter::Switch {
        arms,
        shared: shared_region,
        shared_entries,
    }
}

fn build_region(
    succs: &[Vec<usize>],
    entries: &[usize],
    allowed: &BTreeSet<usize>,
    cont_to: Option<usize>,
    outer_targets: &BTreeSet<usize>,
) -> Option<Region> {
    let mut uniq = Vec::new();
    for &e in entries {
        if allowed.contains(&e) && !uniq.contains(&e) {
            uniq.push(e);
        }
    }
    if uniq.is_empty() {
        return None;
    }
    let reach = reachable_bt(&uniq, succs, allowed);
    if reach.is_empty() {
        return None;
    }

    if uniq.len() > 1 {
        let blocks: Vec<usize> = reach.iter().copied().collect();
        let (sne, sae) = collect_exits(&reach, succs, &BTreeSet::new(), outer_targets);
        let after = build_after(succs, &sne, &sae, &BTreeSet::new(), cont_to, outer_targets);
        return Some(Region::Dispatch {
            entry: uniq[0],
            blocks,
            exits: sae,
            after,
        });
    }

    let e = uniq[0];
    if can_reach_self(e, succs, &reach) {
        let loop_nodes = natural_loop_nodes(e, succs, &reach);
        // Check reducibility: every entry from outside `loop_nodes` (other than `e`)
        // cannot enter a non-header block. (Since `reach` only starts at `e`, all edges
        // into `loop_nodes` from `reach` can only come from `e` itself.)
        let next_allowed: BTreeSet<usize> = reach.difference(&loop_nodes).copied().collect();
        let (next_entries, all_exits) =
            collect_exits(&loop_nodes, succs, &next_allowed, outer_targets);
        let mut loop_rest = loop_nodes.clone();
        loop_rest.remove(&e);
        let mut loop_outer = BTreeSet::new();
        loop_outer.insert(e);
        loop_outer.extend(&all_exits);
        let body = build_block_region(e, succs, &loop_rest, Some(e), &loop_outer);
        let after = build_after(
            succs,
            &next_entries,
            &all_exits,
            &next_allowed,
            cont_to,
            outer_targets,
        );
        return Some(Region::Loop {
            header: e,
            body: Box::new(body),
            exits: all_exits,
            after,
        });
    }

    let mut next_allowed = reach;
    next_allowed.remove(&e);
    Some(build_block_region(
        e,
        succs,
        &next_allowed,
        cont_to,
        outer_targets,
    ))
}

fn build_block_region(
    bb: usize,
    succs: &[Vec<usize>],
    next_allowed: &BTreeSet<usize>,
    cont_to: Option<usize>,
    outer_targets: &BTreeSet<usize>,
) -> Region {
    let sc = succs.get(bb).map(Vec::as_slice).unwrap_or(&[]);
    let in_allowed: Vec<usize> = sc
        .iter()
        .copied()
        .filter(|t| next_allowed.contains(t))
        .collect();

    if in_allowed.is_empty() {
        return Region::Block {
            bb,
            branch: None,
            next: None,
        };
    }

    if in_allowed.len() == 1 {
        let tgt = in_allowed[0];
        let next = build_region(succs, &[tgt], next_allowed, cont_to, outer_targets).map(Box::new);
        return Region::Block {
            bb,
            branch: None,
            next,
        };
    }

    if in_allowed.len() == 2 && sc.len() == 2 {
        let t_tgt = sc[0];
        let f_tgt = sc[1];
        let rt = reachable_bt(&[t_tgt], succs, next_allowed);
        let rf = reachable_bt(&[f_tgt], succs, next_allowed);
        let shared: BTreeSet<usize> = rt.intersection(&rf).copied().collect();
        let t_only: BTreeSet<usize> = rt.difference(&shared).copied().collect();
        let f_only: BTreeSet<usize> = rf.difference(&shared).copied().collect();

        let mut merge_entries_set = BTreeSet::new();
        if shared.contains(&t_tgt) {
            merge_entries_set.insert(t_tgt);
        }
        if shared.contains(&f_tgt) {
            merge_entries_set.insert(f_tgt);
        }
        for &b in t_only.iter().chain(f_only.iter()) {
            if let Some(bsc) = succs.get(b) {
                for &s in bsc {
                    if shared.contains(&s) {
                        merge_entries_set.insert(s);
                    }
                }
            }
        }
        let merge_entries: Vec<usize> = merge_entries_set.into_iter().collect();

        // If a multi-entry merge occurs, fall back to a scoped Dispatch over `next_allowed`
        // so the generated code stays 100% structured with zero multi-entry labels.
        if merge_entries.len() > 1 {
            let blocks: Vec<usize> = next_allowed.iter().copied().collect();
            let (sne, sae) = collect_exits(next_allowed, succs, &BTreeSet::new(), outer_targets);
            let after = build_after(succs, &sne, &sae, &BTreeSet::new(), cont_to, outer_targets);
            let mut next_entries = vec![t_tgt, f_tgt];
            next_entries.dedup();
            return Region::Block {
                bb,
                branch: None,
                next: Some(Box::new(Region::Dispatch {
                    entry: next_entries[0],
                    blocks,
                    exits: sae,
                    after,
                })),
            };
        }

        let mut arm_outer = outer_targets.clone();
        arm_outer.extend(&merge_entries);
        let true_region = if t_only.contains(&t_tgt) {
            build_region(succs, &[t_tgt], &t_only, cont_to, &arm_outer).map(Box::new)
        } else {
            None
        };
        let false_region = if f_only.contains(&f_tgt) {
            build_region(succs, &[f_tgt], &f_only, cont_to, &arm_outer).map(Box::new)
        } else {
            None
        };
        let merge_region = if merge_entries.len() == 1 {
            build_region(succs, &merge_entries, &shared, cont_to, outer_targets).map(Box::new)
        } else {
            None
        };

        return Region::Block {
            bb,
            branch: Some(Box::new(BranchPlan {
                true_target: t_tgt,
                false_target: f_tgt,
                true_region,
                false_region,
                merge_entries,
                merge_region,
            })),
            next: None,
        };
    }

    // Switch (3+ distinct targets inside `next_allowed`): use a clean scoped Dispatch
    // over `next_allowed`.
    let blocks: Vec<usize> = next_allowed.iter().copied().collect();
    let (sne, sae) = collect_exits(next_allowed, succs, &BTreeSet::new(), outer_targets);
    let after = build_after(succs, &sne, &sae, &BTreeSet::new(), cont_to, outer_targets);
    Region::Block {
        bb,
        branch: None,
        next: Some(Box::new(Region::Dispatch {
            entry: in_allowed[0],
            blocks,
            exits: sae,
            after,
        })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_diamond_and_loop() {
        // 0 -> {1,2}, 1 -> 3, 2 -> 3, 3 -> 4, 4 -> {5, 6}, 5 -> 4, 6 -> []
        let succs = vec![
            vec![1, 2],
            vec![3],
            vec![3],
            vec![4],
            vec![5, 6],
            vec![4],
            vec![],
        ];
        let r = structurize(&succs).expect("should structurize");
        assert!(matches!(r, Region::Block { bb: 0, branch: Some(_), .. }));
    }

    #[test]
    fn unreachable_blocks_dropped() {
        let succs = vec![vec![2], vec![3], vec![], vec![]];
        let r = structurize(&succs).expect("should structurize");
        assert_eq!(
            r,
            Region::Block {
                bb: 0,
                branch: None,
                next: Some(Box::new(Region::Block {
                    bb: 2,
                    branch: None,
                    next: None,
                })),
            }
        );
    }
}
