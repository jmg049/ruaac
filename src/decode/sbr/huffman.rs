//! Huffman trees of SBR and parametric stereo.

use crate::bits::BitReader;
use crate::tables::sbr_data as d;

/// A binary tree: each node holds its two branches, a node index, or `!value` for a coded value.
pub(super) struct Tree<const N: usize> {
    nodes: [[i16; 2]; N],
    /// The index of the difference 0.
    centre: i16,
}

/// Longest codeword.
const MAX_LENGTH: usize = 20;

impl<const N: usize> Tree<N> {
    /// The tree of a complete prefix code of `N + 1` entries. Runs at compile time.
    #[allow(clippy::indexing_slicing)] // evaluated by the compiler, which rejects a bad index
    const fn new<const M: usize>(codes: &[(u32, u8); M]) -> Self {
        assert!(N + 1 == M);
        let mut nodes = [[0i16; 2]; N];
        let mut used = 1;
        let mut value = 0;
        while value < M {
            let (code, length) = codes[value];
            assert!(length as usize <= MAX_LENGTH);
            let mut node = 0;
            let mut bit = length;
            while bit > 1 {
                bit -= 1;
                let branch = ((code >> bit) & 1) as usize;
                if nodes[node][branch] == 0 {
                    nodes[node][branch] = used;
                    used += 1;
                }
                node = nodes[node][branch] as usize;
            }
            let leaf = &mut nodes[node][(code & 1) as usize];
            assert!(*leaf == 0);
            *leaf = !(value as i16);
            value += 1;
        }
        assert!(used as usize == N);
        Self {
            nodes,
            centre: (M / 2) as i16,
        }
    }

    /// Reads one coded difference.
    #[inline]
    pub(super) fn read(&self, br: &mut BitReader<'_>) -> i32 {
        let mut window = br.peek(MAX_LENGTH as u32) << (32 - MAX_LENGTH);
        let mut node = 0i16;
        for used in 1..=MAX_LENGTH {
            let branches = self.nodes.get(node as usize).copied().unwrap_or([-1, -1]);
            let [zero, one] = branches;
            node = if window >> 31 == 0 { zero } else { one };
            window <<= 1;
            if node < 0 {
                br.skip(used);
                break;
            }
        }
        i32::from(!node - self.centre)
    }
}

pub(super) static T_ENV_15: Tree<120> = Tree::new(&d::T_ENV_15);
pub(super) static F_ENV_15: Tree<120> = Tree::new(&d::F_ENV_15);
pub(super) static T_BAL_15: Tree<48> = Tree::new(&d::T_BAL_15);
pub(super) static F_BAL_15: Tree<48> = Tree::new(&d::F_BAL_15);
pub(super) static T_ENV_30: Tree<62> = Tree::new(&d::T_ENV_30);
pub(super) static F_ENV_30: Tree<62> = Tree::new(&d::F_ENV_30);
pub(super) static T_BAL_30: Tree<24> = Tree::new(&d::T_BAL_30);
pub(super) static F_BAL_30: Tree<24> = Tree::new(&d::F_BAL_30);
pub(super) static T_NOISE: Tree<62> = Tree::new(&d::T_NOISE);
pub(super) static T_NOISE_BAL: Tree<24> = Tree::new(&d::T_NOISE_BAL);
pub(super) static T_IID: Tree<28> = Tree::new(&d::T_IID);
pub(super) static F_IID: Tree<28> = Tree::new(&d::F_IID);
pub(super) static T_IID_FINE: Tree<60> = Tree::new(&d::T_IID_FINE);
pub(super) static F_IID_FINE: Tree<60> = Tree::new(&d::F_IID_FINE);
pub(super) static T_ICC: Tree<14> = Tree::new(&d::T_ICC);
pub(super) static F_ICC: Tree<14> = Tree::new(&d::F_ICC);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::{BitWriter, PADDING};

    fn check<const N: usize>(tree: &Tree<N>, codes: &[(u32, u8)]) {
        let mut w = BitWriter::new();
        for &(code, length) in codes {
            w.write(code, u32::from(length));
        }
        let mut data = w.finish();
        let len = data.len();
        data.resize(len + PADDING, 0);
        let mut br = BitReader::new(&data, len).unwrap();
        for value in 0..codes.len() as i32 {
            assert_eq!(tree.read(&mut br), value - codes.len() as i32 / 2);
        }
    }

    #[test]
    fn trees_read_their_codes() {
        check(&T_ENV_15, &d::T_ENV_15);
        check(&F_ENV_15, &d::F_ENV_15);
        check(&T_BAL_15, &d::T_BAL_15);
        check(&F_BAL_30, &d::F_BAL_30);
        check(&T_NOISE_BAL, &d::T_NOISE_BAL);
        check(&F_IID_FINE, &d::F_IID_FINE);
        check(&T_ICC, &d::T_ICC);
    }
}
