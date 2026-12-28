use crate::prng_helpers::splitmix64;
use crate::ternary_ml::TrinarizedSpikingLayer;

pub struct MutationDelta {}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /*
    Tesslation learning is for binary and ternary neural networks,
    so far I understand that it is a method of mutating weights
    by going though the networks and filping sections and
    tracking the change in the outputs to nearing the expected.
     */
    /// For the full tesslation you just focus on mutating a small seris of weights
    /// in a select layer and mutate till an improvement is noticed.
    pub fn patch_mutate(&mut self, x1: usize, x2: usize) {}
    pub fn pinpoint_mutate(&mut self, x: usize) {}
}
