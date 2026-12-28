/// Single-layer floating-point neural network that acts as a shadow teacher
/// for the trinarized spiking layer during training.
///
/// This model learns via backpropagation and can be quantized into
/// a TrinarizedSpikingLayer for bitwise inference.
#[derive(Clone)]
pub struct FloatShadowLayer {
    /// Input weights: weights[input][neuron]
    pub weights: [[f32; 64]; 64],
    /// Bias for each neuron
    pub bias: [f32; 64],
    /// Current activations
    pub activations: [f32; 64],
}

impl FloatShadowLayer {
    /// Create a new shadow layer with random weights in [-0.5, 0.5].
    pub fn new() -> Self {
        let mut layer = Self {
            weights: [[0.0f32; 64]; 64],
            bias: [0.0f32; 64],
            activations: [0.0f32; 64],
        };

        for i in 0..64 {
            layer.bias[i] = 0.0;
            for j in 0..64 {
                layer.weights[i][j] = if i == j { 0.5 } else { -0.1 };
            }
        }

        layer
    }

    /// Forward pass through the layer.
    ///
    /// Computes: activations[i] = leaky_relu(sum(weights[j][i] * input[j]) + bias[i])
    /// where input is the previous layer's activations.
    ///
    /// Results are stored in self.activations.
    pub fn forward(&mut self, input: &[f32], input_len: usize) -> &[f32] {
        for i in 0..64 {
            let mut sum = self.bias[i];
            for j in 0..input_len.min(64) {
                sum += input[j] * self.weights[j][i];
            }
            self.activations[i] = leaky_relu(sum);
        }
        &self.activations
    }

    /// Backpropagate gradients and update weights.
    ///
    /// Uses gradient descent with leaky ReLU derivatives.
    /// target is the desired output (same size as activations).
    pub fn backpropagate(&mut self, target: &[f32], input: &[f32], lr: f32) {
        // Compute output gradients
        let mut delta = [0.0f32; 64];
        for i in 0..64 {
            let deriv = if self.activations[i] > 0.0 { 1.0 } else { 0.01 };
            delta[i] = (target[i] - self.activations[i]) * deriv;
        }

        // Update weights and biases
        for i in 0..64 {
            self.bias[i] += lr * delta[i];
            for j in 0..64 {
                self.weights[j][i] += lr * delta[i] * input[j];
            }
        }
    }

    /// Quantize this layer into a TrinarizedSpikingLayer.
    ///
    /// Converts each weight w to ternary:
    /// w >= threshold` → ternary +1
    /// w <= -threshold` → ternary -1
    /// Otherwise → ternary 0
    pub fn quantize<const IN_CHUNKS: usize, const OUT_NEURONS_Q: usize, const OUT_CHUNKS_Q: usize>(
        &self,
        threshold_quant: f32,
    ) -> crate::ternary_ml::TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS_Q, OUT_CHUNKS_Q>
    where
        [(); OUT_NEURONS_Q]:,
    {
        let mut weights_out = [[(0u64, 0u64); IN_CHUNKS]; OUT_NEURONS_Q];
        let mut thresholds = [0i32; OUT_NEURONS_Q];

        for i in 0..OUT_NEURONS_Q {
            for j in 0..IN_CHUNKS {
                let w = self.weights[j % 64][i % 64];
                let (pos, neg) = quantize_ternary(w, threshold_quant);
                weights_out[i][j] = (pos, neg);
            }
        }

        for i in 0..OUT_NEURONS_Q {
            let mag = self.bias[i % 64];
            if mag >= 0.5 {
                thresholds[i] = 1;
            } else if mag <= -0.5 {
                thresholds[i] = -1;
            }
        }

        crate::ternary_ml::TrinarizedSpikingLayer {
            weights: weights_out,
            thresholds,
        }
    }
}

/// Extension methods for TrinarizedSpikingLayer to quantize from a FloatShadowLayer
impl<const IN_CHUNKS: usize, const OUT_NEURONS_Q: usize, const OUT_CHUNKS_Q: usize>
    crate::ternary_ml::TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS_Q, OUT_CHUNKS_Q>
{
    /// Quantize a FloatShadowLayer into this trinarized layer.
    ///
    /// Converts each weight w to ternary:
    /// w >= threshold` → ternary +1
    /// w <= -threshold` → ternary -1
    /// Otherwise → ternary 0
    pub fn quantize_from_shadow_layer(shadow: &FloatShadowLayer, threshold_quant: f32) -> Self {
        let mut weights_out = [[(0u64, 0u64); IN_CHUNKS]; OUT_NEURONS_Q];
        let mut thresholds = [0i32; OUT_NEURONS_Q];

        for i in 0..OUT_NEURONS_Q {
            for j in 0..IN_CHUNKS {
                let w = shadow.weights[j % 64][i % 64];
                let (pos, neg) = quantize_ternary(w, threshold_quant);
                weights_out[i][j] = (pos, neg);
            }
        }

        for i in 0..OUT_NEURONS_Q {
            let mag = shadow.bias[i % 64];
            if mag >= 0.5 {
                thresholds[i] = 1;
            } else if mag <= -0.5 {
                thresholds[i] = -1;
            }
        }

        Self {
            weights: weights_out,
            thresholds,
        }
    }
}

/// Leaky ReLU activation
#[inline(always)]
const fn leaky_relu(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.01 * x }
}

/// Quantize a single float weight into ternary (pos, neg) bits.
#[inline(always)]
fn quantize_ternary(w: f32, threshold: f32) -> (u64, u64) {
    if w >= threshold {
        (0xFF_FF_FF_FF, 0) // +1: set pos bits, clear neg
    } else if w <= -threshold {
        (0, 0xFF_FF_FF_FF) // -1: set neg bits, clear pos
    } else {
        (0, 0) // 0: both clear
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shadow_layer_forward() {
        let mut layer = FloatShadowLayer::new();
        let input = [0.5f32; 32];
        let _output = layer.forward(&input, 32);
    }

    #[test]
    fn test_quantize_ternary() {
        assert_eq!(quantize_ternary(0.5, 0.4), (0xFF_FF_FF_FF, 0));
        assert_eq!(quantize_ternary(-0.5, 0.4), (0, 0xFF_FF_FF_FF));
        assert_eq!(quantize_ternary(0.1, 0.4), (0, 0));
    }

    #[test]
    fn test_quantize_from_shadow_layer() {
        let shadow = FloatShadowLayer::new();
        let _layer =
            <crate::ternary_ml::TrinarizedSpikingLayer<8, 64, 1>>::quantize_from_shadow_layer(
                &shadow, 0.1,
            );
    }
}
