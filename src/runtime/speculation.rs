//! In-memory n-gram hints for verified speculative decoding.
//!
//! This is not an answer cache or trusted KV state. Prompt tokens may contain
//! untrusted external data, and even previously generated tokens are only draft
//! candidates. The caller must verify every candidate against real native batch
//! logits before accepting or emitting it. Generated EOS tokens are not recorded.

use std::{collections::HashMap, hash::Hash};

use llama_cpp_2::token::LlamaToken;

const CONTEXT_6: usize = 6;
const CONTEXT_4: usize = 4;
pub(super) const MAX_DRAFT_TOKENS: usize = 63;
const MAX_HISTORY_TOKENS: usize = 32_768;
const NO_FALLBACK: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct MatchEntry {
    record: u32,
    start: u32,
    fallback_start: u32,
}

fn insert_entry<K: Eq + Hash>(
    map: &mut HashMap<K, MatchEntry>,
    key: K,
    record: u32,
    next: u32,
    max_draft: usize,
) {
    match map.get_mut(&key) {
        None => {
            map.insert(
                key,
                MatchEntry {
                    record,
                    start: next,
                    fallback_start: NO_FALLBACK,
                },
            );
        }
        Some(entry) => {
            if entry.record != record {
                *entry = MatchEntry {
                    record,
                    start: next,
                    fallback_start: NO_FALLBACK,
                };
            } else {
                let prev = entry.start;
                if entry.fallback_start == NO_FALLBACK
                    || (next as usize).saturating_sub(prev as usize) >= max_draft
                {
                    entry.fallback_start = prev;
                }
                entry.start = next;
            }
        }
    }
}

/// Bounded, session-local token history; nothing is persisted to disk.
///
/// Each remembered prompt/output pair is a separate record. Matches can cross
/// its prompt/output boundary, but never cross between unrelated records.
/// Supports O(1) incremental live token indexing during generation and
/// hierarchical 6-gram -> 4-gram lookup.
#[derive(Default)]
pub(super) struct DraftHistory {
    tokens: Vec<LlamaToken>,
    record_ends: Vec<usize>,
    continuations_6: HashMap<[i32; CONTEXT_6], MatchEntry>,
    continuations_4: HashMap<[i32; CONTEXT_4], MatchEntry>,
}

impl DraftHistory {
    fn slice_for_entry(&self, entry: MatchEntry, max: usize) -> Vec<LlamaToken> {
        let Some(&end) = self.record_ends.get(entry.record as usize) else {
            return Vec::new();
        };
        let start1 = entry.start as usize;
        let len1 = end.saturating_sub(start1).min(max);
        let (chosen_start, chosen_len) = if entry.fallback_start != NO_FALLBACK {
            let start2 = entry.fallback_start as usize;
            let len2 = end.saturating_sub(start2).min(max);
            if len2 > len1 {
                (start2, len2)
            } else {
                (start1, len1)
            }
        } else {
            (start1, len1)
        };
        if chosen_len == 0 {
            return Vec::new();
        }
        self.tokens[chosen_start..chosen_start + chosen_len].to_vec()
    }

    fn index_position(&mut self, record: u32, rec_start: usize, next: usize) {
        let available = next - rec_start;
        let next_u32 = next as u32;
        if available >= CONTEXT_4 {
            let w = &self.tokens[next - CONTEXT_4..next];
            insert_entry(
                &mut self.continuations_4,
                [w[0].0, w[1].0, w[2].0, w[3].0],
                record,
                next_u32,
                MAX_DRAFT_TOKENS,
            );
        }
        if available >= CONTEXT_6 {
            let w = &self.tokens[next - CONTEXT_6..next];
            insert_entry(
                &mut self.continuations_6,
                [w[0].0, w[1].0, w[2].0, w[3].0, w[4].0, w[5].0],
                record,
                next_u32,
                MAX_DRAFT_TOKENS,
            );
        }
    }

    fn index_record(&mut self, record: u32, start: usize, end: usize) {
        for next in (start + CONTEXT_4)..end {
            self.index_position(record, start, next);
        }
    }

    fn rebuild_index(&mut self) {
        self.continuations_6.clear();
        self.continuations_4.clear();
        let mut start = 0;
        let record_count = self.record_ends.len();
        for rec in 0..record_count {
            let end = self.record_ends[rec];
            self.index_record(rec as u32, start, end);
            start = end;
        }
    }

    fn evict_front(&mut self, remove: usize) {
        if remove == 0 {
            return;
        }
        let remove = remove.min(self.tokens.len());
        self.tokens.drain(..remove);
        self.record_ends.retain_mut(|end| {
            if *end <= remove {
                false
            } else {
                *end -= remove;
                true
            }
        });
        self.rebuild_index();
    }

    /// Suggest tokens *after* the already model-selected `first` token.
    ///
    /// Queries longest context first (6-gram, then 4-gram), choosing the most
    /// recent record with a following token. Within that record, prefers a
    /// longer continuation up to `max`, then the latest occurrence. Returns at
    /// most `MAX_DRAFT_TOKENS` unverified candidates, all requiring native-logit
    /// verification.
    pub(super) fn propose(
        &self,
        tail: &[LlamaToken],
        first: LlamaToken,
        max: usize,
    ) -> Vec<LlamaToken> {
        let max = max.min(MAX_DRAFT_TOKENS);
        if max == 0 || tail.len() < CONTEXT_4 - 1 {
            return Vec::new();
        }
        if tail.len() >= CONTEXT_6 - 1 {
            let t = &tail[tail.len() - (CONTEXT_6 - 1)..];
            let key = [t[0].0, t[1].0, t[2].0, t[3].0, t[4].0, first.0];
            if let Some(&entry) = self.continuations_6.get(&key) {
                let draft = self.slice_for_entry(entry, max);
                if !draft.is_empty() {
                    return draft;
                }
            }
        }
        let t = &tail[tail.len() - (CONTEXT_4 - 1)..];
        let key = [t[0].0, t[1].0, t[2].0, first.0];
        if let Some(&entry) = self.continuations_4.get(&key) {
            return self.slice_for_entry(entry, max);
        }
        Vec::new()
    }

    /// Start a new active record initialized with `prompt` tokens.
    ///
    /// Subsequent calls to `push_live_token` append verified generated tokens
    /// to this same record in O(1) amortized time.
    pub(super) fn begin_record(&mut self, prompt: &[LlamaToken]) {
        let prompt_len = prompt.len().min(MAX_HISTORY_TOKENS);
        let remove = self
            .tokens
            .len()
            .saturating_sub(MAX_HISTORY_TOKENS - prompt_len);
        if remove > 0 {
            self.evict_front(remove);
        }
        let start = self.tokens.len();
        self.tokens
            .extend_from_slice(&prompt[prompt.len() - prompt_len..]);
        let end = self.tokens.len();
        self.record_ends.push(end);
        let rec = (self.record_ends.len() - 1) as u32;
        self.index_record(rec, start, end);
    }

    /// Append one newly verified non-EOS token to the active record and update
    /// the n-gram indexes in O(1) amortized time.
    pub(super) fn push_live_token(&mut self, token: LlamaToken) {
        if self.tokens.len() >= MAX_HISTORY_TOKENS {
            self.evict_front(MAX_HISTORY_TOKENS / 4);
        }
        if self.record_ends.is_empty() {
            self.record_ends.push(self.tokens.len());
        }
        let next = self.tokens.len();
        self.tokens.push(token);
        let rec_idx = self.record_ends.len() - 1;
        self.record_ends[rec_idx] = self.tokens.len();
        let rec_start = if rec_idx == 0 {
            0
        } else {
            self.record_ends[rec_idx - 1]
        };
        self.index_position(rec_idx as u32, rec_start, next);
    }

    /// Remember a prompt and its verified generated tokens, excluding EOS.
    ///
    /// Retains at most 32,768 tokens, evicting the oldest tokens first. Oversized
    /// records retain only their suffix. Remembered content is only a hint for
    /// future verification, never permission to replay output.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn remember(&mut self, prompt: &[LlamaToken], generated: &[LlamaToken]) {
        let generated_len = generated.len().min(MAX_HISTORY_TOKENS);
        let prompt_len = prompt.len().min(MAX_HISTORY_TOKENS - generated_len);
        let incoming_len = prompt_len + generated_len;
        if incoming_len == 0 {
            return;
        }

        let remove = self
            .tokens
            .len()
            .saturating_sub(MAX_HISTORY_TOKENS - incoming_len);
        if remove > 0 {
            self.evict_front(remove);
        }
        let start = self.tokens.len();
        self.tokens
            .extend_from_slice(&prompt[prompt.len() - prompt_len..]);
        self.tokens
            .extend_from_slice(&generated[generated.len() - generated_len..]);
        let end = self.tokens.len();
        self.record_ends.push(end);
        let rec = (self.record_ends.len() - 1) as u32;
        self.index_record(rec, start, end);
    }

    /// Forget all history and indexed hints (not a secure memory wipe).
    pub(super) fn clear(&mut self) {
        self.tokens.clear();
        self.record_ends.clear();
        self.continuations_6.clear();
        self.continuations_4.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(ids: &[i32]) -> Vec<LlamaToken> {
        ids.iter().copied().map(LlamaToken).collect()
    }

    #[test]
    fn empty_short_zero_and_missing_contexts_return_no_draft() {
        let mut history = DraftHistory::default();
        let tail = tokens(&[1, 2, 3]);
        assert!(history.propose(&tail, LlamaToken(4), 15).is_empty());
        history.remember(&tokens(&[1, 2, 3, 4]), &tokens(&[5, 6]));
        for len in 0..3 {
            assert!(history.propose(&tail[..len], LlamaToken(4), 15).is_empty());
        }
        assert!(history.propose(&tail, LlamaToken(4), 0).is_empty());
        assert!(history.propose(&tail, LlamaToken(9), 15).is_empty());
        assert!(
            history
                .propose(&tokens(&[9, 2, 3]), LlamaToken(4), 15)
                .is_empty()
        );
    }

    #[test]
    fn uses_last_three_tail_tokens_and_returns_only_following_tokens() {
        let mut history = DraftHistory::default();
        history.remember(&tokens(&[1, 2]), &tokens(&[3, 4, 5, 6]));
        assert_eq!(
            history.propose(&tokens(&[99, 1, 2, 3]), LlamaToken(4), 15),
            tokens(&[5, 6])
        );
    }

    #[test]
    fn most_recent_record_wins_without_crossing_record_boundaries() {
        let mut history = DraftHistory::default();
        history.remember(&tokens(&[1, 2, 3, 4]), &tokens(&[5, 6]));
        history.remember(&tokens(&[1, 2, 3, 4]), &tokens(&[9]));
        assert_eq!(
            history.propose(&tokens(&[1, 2, 3]), LlamaToken(4), 15),
            tokens(&[9])
        );
        assert!(
            history
                .propose(&tokens(&[3, 4, 9]), LlamaToken(1), 15)
                .is_empty()
        );
    }

    #[test]
    fn drafts_and_history_are_bounded_and_can_be_forgotten() {
        let mut history = DraftHistory::default();
        let sequence: Vec<_> = (0..MAX_HISTORY_TOKENS as i32 + 100)
            .map(LlamaToken)
            .collect();
        history.remember(&[], &sequence);
        assert_eq!(history.tokens.len(), MAX_HISTORY_TOKENS);
        assert_eq!(
            history
                .propose(&tokens(&[100, 101, 102]), LlamaToken(103), 100)
                .len(),
            MAX_DRAFT_TOKENS
        );
        assert_eq!(
            history.propose(&tokens(&[100, 101, 102]), LlamaToken(103), 2),
            tokens(&[104, 105])
        );
        history.clear();
        assert!(
            history.tokens.is_empty()
                && history.continuations_6.is_empty()
                && history.continuations_4.is_empty()
        );
    }

    #[test]
    fn short_repeated_tail_does_not_hide_full_continuation_in_same_record() {
        let mut history = DraftHistory::default();
        let repeated: Vec<_> = [1, 2, 3, 4]
            .into_iter()
            .cycle()
            .take(80)
            .map(LlamaToken)
            .collect();
        history.remember(&repeated, &[]);
        assert_eq!(
            history.propose(&tokens(&[1, 2, 3]), LlamaToken(4), 15),
            tokens(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3])
        );
        assert_eq!(
            history.propose(&tokens(&[1, 2, 3]), LlamaToken(4), 63).len(),
            63
        );
    }

    #[test]
    fn live_token_indexing_proposes_in_turn_repetitions_immediately() {
        let mut history = DraftHistory::default();
        history.begin_record(&tokens(&[10, 11]));
        for id in [20, 21, 22, 23, 24, 25, 26, 99, 20, 21, 22, 23] {
            history.push_live_token(LlamaToken(id));
        }
        assert_eq!(
            history.propose(&tokens(&[99, 20, 21, 22]), LlamaToken(23), 15),
            tokens(&[24, 25, 26, 99, 20, 21, 22, 23])
        );
    }

    #[test]
    fn six_gram_disambiguates_over_four_gram() {
        let mut history = DraftHistory::default();
        history.remember(
            &tokens(&[
                10, 11, 1, 2, 3, 4, 100, 101, 102, 103, 104, 105,
                20, 21, 1, 2, 3, 4, 200, 201, 202, 203, 204, 205,
            ]),
            &[],
        );
        // 6-gram [10, 11, 1, 2, 3, 4] selects 100.. even though 4-gram [1, 2, 3, 4] was later seen with 200..
        assert_eq!(
            history.propose(&tokens(&[10, 11, 1, 2, 3]), LlamaToken(4), 15),
            tokens(&[100, 101, 102, 103, 104, 105, 20, 21, 1, 2, 3, 4, 200, 201, 202])
        );
        // 4-gram fallback when 6-gram misses selects the latest equally-long 4-gram continuation (200..).
        assert_eq!(
            history.propose(&tokens(&[99, 99, 1, 2, 3]), LlamaToken(4), 6),
            tokens(&[200, 201, 202, 203, 204, 205])
        );
    }

    #[test]
    fn live_push_eviction_keeps_history_bounded() {
        let mut history = DraftHistory::default();
        history.begin_record(&[]);
        for id in 0..(MAX_HISTORY_TOKENS as i32 + 500) {
            history.push_live_token(LlamaToken(id));
        }
        assert!(history.tokens.len() <= MAX_HISTORY_TOKENS);
        assert_eq!(
            history.propose(
                &tokens(&[MAX_HISTORY_TOKENS as i32 + 10, MAX_HISTORY_TOKENS as i32 + 11, MAX_HISTORY_TOKENS as i32 + 12]),
                LlamaToken(MAX_HISTORY_TOKENS as i32 + 13),
                5,
            ),
            tokens(&[
                MAX_HISTORY_TOKENS as i32 + 14,
                MAX_HISTORY_TOKENS as i32 + 15,
                MAX_HISTORY_TOKENS as i32 + 16,
                MAX_HISTORY_TOKENS as i32 + 17,
                MAX_HISTORY_TOKENS as i32 + 18,
            ])
        );
    }
}
