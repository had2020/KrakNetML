use crate::ternary_ml::TrinarizedSpikingLayer;

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    pub fn binary_coordinate_descent() {}

    /*
    Tesslation learning is for binary and ternary neural networks,
    so far I understand that it is a method of mutating weights
    by going though the networks and filping sections and
    tracking the change in the outputs to nearing the expected.
     */
    pub fn tesslation_adjest() {}

    // rest TODO!
    pub fn merge() {}
    pub fn apply_shadow_delta() {}
    pub fn deadzone_shift() {}
    pub fn xor_perturb_step() {}
    pub fn stochastic_bit_shift_update() {}
    pub fn hebbian_surprise_update() {}
    pub fn consolidate_lock_mask() {}
    pub fn homeostatic_threshold_shift() {}
}
