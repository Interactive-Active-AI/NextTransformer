// One entry per design. A design can expose several classes or use multiple kernels.
// All designs can be imported directly from flash_residuals. The shared operators
// use the public entry points in their own packages.
function design(name: string, file: string, api: string, description: string, experiment: string) {
  return {name, file: 'modules/' + file + '.py', module: 'flash_residuals', api, description, experiment};
}

function component(name: string, api: string, description: string, experiment: string) {
  const norm = name === 'RMSNorm';
  return {
    name, api, description, experiment,
    module: 'flash_residuals.ops.' + (norm ? 'common' : 'base'),
    file: norm ? 'ops/common/rms_norm.py' : name === 'GradSum' ? 'ops/base/fused.py' : 'ops/base/__init__.py',
  };
}

export const catalog = [
  {
    name: 'Methods & variants',
    groups: [
      {label: 'Scale or gate an update', items: [
        design('ReZero', 'rezero', 'ReZero',
          'One learned number controls how much of a layer’s output to add. It starts at zero, so the input initially passes through unchanged.',
          'Change init_value and compare the first few training steps.'),
        design('LayerScale', 'layerscale', 'LayerScale',
          'Give each channel its own scale. A layer can change some channels a little and others a lot.',
          'Match the starting scale in ReZero to isolate the effect of using one weight per channel.'),
        design('Gated Residual', 'gated', 'GatedResidual',
          'Learn a read gate for each channel and a write gate for each stream.',
          'Set save_read_gate=False to recompute gates in the backward pass and measure the memory saved.'),
      ]},
      {label: 'Pass several streams between layers', items: [
        design('HC', 'hc', 'HyperConnection',
          'Each token learns which streams to read, how to mix them and where to write the layer output.',
          'Inspect the mixed state returned by read before you add the new output.'),
        design('mHC', 'mhc', 'ManifoldHyperConnection',
          'The mixing weights stay nonnegative. Alternating row and column normalization brings each sum close to one.',
          'Compare read and write with the deferred mix shown in the example below.'),
        design('SimpleHC', 'simplehc', 'SimpleHCGroupGates',
          'A group of sublayers predicts its gates together and writes the streams back once. Later sublayers can still use earlier outputs.',
          'Try groups of two and four while keeping the number of layers fixed.'),
        design('Single-Pass mHC', 'mhc', 'SinglePassMHC',
          'Pass weights between sublayers. One step can write this output, read the next input and predict later weights.',
          'Compare the ref, fuse_update_read and fuse_all modes with the same predictors.'),
        design('iHC', 'ihc', 'IdentityHyperConnection',
          'Keep each stream in place. The model learns how strongly to read and write each stream, skipping the mixing matrix.',
          'Compare with HC at the same width and number of streams.'),
        design('MoRE', 'more', 'MultiChannelResidualMapping',
          'Divide the channels into groups. Each group learns how much to read from and write to each stream.',
          'Keep rank fixed and try different group counts that divide the hidden width.'),
        design('xHC', 'xhc', 'XHyperConnection',
          'By default the layer reads sixteen streams and updates four. The other twelve carry their values forward.',
          'Change the sublayer index to rotate the active streams.'),
        design('ButterflyRes', 'butterfly_res', 'ButterflySublayer, ButterflyReadout',
          'Three rounds of pairwise rotations mix eight streams. The readout returns to the original hidden width.',
          'Keep the inputs fixed and toggle reverse_bf to change the order of rotation.'),
      ]},
      {label: 'Read from earlier layers', items: [
        design('AttnRes', 'attnres', 'AttentionResidualRead',
          'At each token position, attention decides how much to take from each earlier layer or block.',
          'Give the same reader individual layer states, then sums over blocks of layers.'),
        design('Multi-Query Block AttnRes', 'attnres', 'MultiQueryAttentionResidualRead',
          'Several queries read one shared history. Each can learn a different combination of earlier blocks.',
          'Use normalize_values to compare raw and normalized values.'),
        design('Block MSAR', 'msar', 'TemporalAugmentation, DepthRead',
          'A block keeps its running sum and three filtered copies that cover the last 4, 8 and 12 positions. A depth read combines the four streams.',
          'Compare saving each read with rebuilding it during the backward pass.'),
      ]},
    ],
  },
  {
    name: 'Research directions',
    groups: [
      {label: 'Change how streams mix', items: [
        design('mHC-lite', 'research', 'MHCLite',
          'Four streams can be rearranged in 24 ways. Learn a weight for each arrangement and combine the results.',
          'Keep the sublayer fixed and compare this with iterative normalization in mHC.'),
        design('TPHC', 'research', 'TensorParallelHyperConnection',
          'Simulate splitting the hidden width across devices. The shards share small summaries to predict common gates.',
          'Vary tp_size to estimate communication volume. The simulation does not time a distributed run.'),
      ]},
      {label: 'Change what a layer remembers', items: [
        design('MHAR', 'research', 'MultiHeadAttentionResidual',
          'Each head reads a slice of the channels and chooses its own blend of earlier layers.',
          'Compare one and four heads on the same history at a width divisible by four.'),
        design('Delta AttnRes', 'research', 'DeltaAttentionResidual',
          'Keep the first state and attend to the changes between successive layers.',
          'Pass the original states in order. The reader forms differences as it goes.'),
        design('DAR', 'research', 'DualAttentionResidual',
          'Two streams consult each other’s history to decide which of their own past values to read.',
          'Keep both readers fixed and change the write gate.'),
        design('M3Former', 'research', 'M3FormerResidual',
          'Queries, keys, values and the residual each learn a different blend of the same layer history.',
          'Set use_init_gate=True to start all four branches from the latest state.'),
      ]},
    ],
  },
  {
    name: 'Building blocks',
    groups: [
      {label: 'Combine states and normalize', items: [
        component('RMSNorm', 'rms_norm',
          'Normalize the last dimension by its root mean square, without learned weights.',
          'Use it on a sublayer input or to prepare keys for a depth read.'),
        component('ResidualMix', 'residual_mix',
          'Mix a current state and an earlier input. Two scalar weights set their relative contributions.',
          'Keep the earlier input fixed at the embedding and learn both weights at each layer.'),
        component('AddNorm', 'add_norm',
          'Add a layer update and return both the sum and its RMS-normalized copy.',
          'Pass the sum to the next residual update and the normalized copy to the next sublayer.'),
        component('MixNorm', 'mix_norm',
          'Mix two states, then return both the mixture and its normalized copy.',
          'Use it when a skip connection ends just before a pre-norm layer.'),
        component('AddMixNorm', 'add_mix_norm',
          'Add the update, mix in the original input and also return the normalized result.',
          'Vary the two mixing weights by depth while keeping the same kernel.'),
      ]},
      {label: 'Update values or accumulate gradients', items: [
        component('ValueResidual', 'value_residual',
          'A gate controls how much of an embedding is added to each attention value vector.',
          'Supply one gate per value vector. It scales all channels in that vector.'),
        component('GradSum', 'GradSum',
          'This Triton backward helper accumulates gradients from blocks that share the same input.',
          'Use it in a custom fused loop that tracks outstanding contributions. Ordinary calls can leave shared unset.'),
      ]},
    ],
  },
];
