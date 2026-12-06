/// Match the native greedy sampler's strict comparison over borrowed logits.
/// The first maximum wins, including signed-zero ties. A NaN at position zero
/// keeps that position selected, while later NaNs never win.
pub(super) fn index(logits: &[f32]) -> Option<usize> {
    let first = *logits.first()?;
    if first.is_nan() {
        return Some(0);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if logits.len() >= 32 && logits.len() <= u32::MAX as usize {
        return Some(neon_index(logits, first));
    }
    Some(finish(first, 0, &logits[1..], 1))
}

fn finish(mut best: f32, mut selected: usize, tail: &[f32], offset: usize) -> usize {
    for (index, &value) in tail.iter().enumerate() {
        if value > best {
            best = value;
            selected = offset + index;
        }
    }
    selected
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn neon_index(logits: &[f32], first: f32) -> usize {
    use std::arch::aarch64::*;

    let mut blocks = logits.chunks_exact(16);
    // The compiled target supports NEON. Every load below consumes four
    // elements of a complete 16-element block. The index fits into u32.
    let (best, selected) = unsafe {
        let mut scores = [vdupq_n_f32(first); 4];
        let mut indices = [vdupq_n_u32(0); 4];
        let lane_ids = [0, 1, 2, 3];
        let lanes = vld1q_u32(lane_ids.as_ptr());
        let four = vdupq_n_u32(4);
        let sixteen = vdupq_n_u32(16);
        let mut cursor = [
            lanes,
            vaddq_u32(lanes, four),
            vaddq_u32(lanes, vdupq_n_u32(8)),
            vaddq_u32(lanes, vdupq_n_u32(12)),
        ];
        for block in blocks.by_ref() {
            for lane in 0..4 {
                let values = vld1q_f32(block.as_ptr().add(lane * 4));
                let greater = vcgtq_f32(values, scores[lane]);
                scores[lane] = vbslq_f32(greater, values, scores[lane]);
                indices[lane] = vbslq_u32(greater, cursor[lane], indices[lane]);
                cursor[lane] = vaddq_u32(cursor[lane], sixteen);
            }
        }
        let mut best = first;
        let mut selected = 0;
        for lane in 0..4 {
            let mut values = [0.0; 4];
            let mut locations = [0; 4];
            vst1q_f32(values.as_mut_ptr(), scores[lane]);
            vst1q_u32(locations.as_mut_ptr(), indices[lane]);
            for (value, location) in values.into_iter().zip(locations) {
                let location = location as usize;
                if value > best || (value == best && location < selected) {
                    best = value;
                    selected = location;
                }
            }
        }
        (best, selected)
    };
    let tail = blocks.remainder();
    finish(best, selected, tail, logits.len() - tail.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_lanes_and_tail_match_strict_scalar_selection() {
        let values = [-2.0, -0.0, 0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.0];
        for len in [1, 4, 15, 16, 31, 32, 33, 47, 64, 99, 257] {
            for phase in 0..64 {
                let logits: Vec<_> = (0..len)
                    .map(|i| values[(i * i + i * phase + phase) % values.len()])
                    .collect();
                let expected = finish(logits[0], 0, &logits[1..], 1);
                assert_eq!(index(&logits), Some(expected));
            }
        }
        let mut logits = vec![-1.0; 150_723];
        logits[29] = 2.0;
        logits[32] = 2.0;
        assert_eq!(index(&logits), Some(29));
        logits[150_722] = 3.0;
        assert_eq!(index(&logits), Some(150_722));
        logits[0] = f32::NAN;
        assert_eq!(index(&logits), Some(0));
        assert_eq!(index(&[]), None);
    }
}
