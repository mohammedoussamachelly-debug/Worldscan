// Stable radix sort, one byte per pass, without subgroups (Firefox and Safari lack them).
//
// histogram  count each byte value in every block of keys
// reduce, prefix, spread  turn the counts into the place where each block writes
// scatter    move the keys, keeping equal ones in order

const GROUP = 256u;
const ROUNDS = 15u;
const BLOCK = GROUP * ROUNDS;
const DIGITS = 256u;

struct Params { shift: u32, count: u32, blocks: u32 }

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> table: array<u32>; // [digit][block]
@group(0) @binding(2) var<storage, read_write> sums: array<u32>;
@group(0) @binding(3) var<storage, read> keysIn: array<u32>;
@group(0) @binding(4) var<storage, read> valuesIn: array<u32>;
@group(0) @binding(5) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(6) var<storage, read_write> valuesOut: array<u32>;

fn digitOf(key: u32) -> u32 { return (key >> params.shift) & 0xffu; }

var<workgroup> counts: array<atomic<u32>, DIGITS>;

@compute @workgroup_size(256)
fn histogram(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3u) {
  for (var round = 0u; round < ROUNDS; round++) {
    let i = group.x * BLOCK + round * GROUP + lane;
    if (i < params.count) { atomicAdd(&counts[digitOf(keysIn[i])], 1u); }
  }
  workgroupBarrier();
  table[lane * params.blocks + group.x] = atomicLoad(&counts[lane]);
}

// The table has 256 * blocks entries: sum rows of 256, add up the sums, then finish each row.
@compute @workgroup_size(1)
fn reduce(@builtin(workgroup_id) group: vec3u) {
  var sum = 0u;
  for (var i = 0u; i < 256u; i++) { sum += table[group.x * 256u + i]; }
  sums[group.x] = sum;
}

@compute @workgroup_size(1)
fn prefix() {
  var before = 0u;
  for (var i = 0u; i < params.blocks; i++) {
    let sum = sums[i];
    sums[i] = before;
    before += sum;
  }
}

@compute @workgroup_size(1)
fn spread(@builtin(workgroup_id) group: vec3u) {
  var before = sums[group.x];
  for (var i = 0u; i < 256u; i++) {
    let at = group.x * 256u + i;
    let count = table[at];
    table[at] = before;
    before += count;
  }
}

var<workgroup> next: array<atomic<u32>, DIGITS>;
// For each digit, one bit per lane: which of the 256 lanes hold this digit now.
var<workgroup> holders: array<atomic<u32>, DIGITS * 8u>;

@compute @workgroup_size(256)
fn scatter(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3u) {
  atomicStore(&next[lane], table[lane * params.blocks + group.x]);
  workgroupBarrier();
  let word = lane / 32u;
  let bit = 1u << (lane % 32u);
  for (var round = 0u; round < ROUNDS; round++) {
    let i = group.x * BLOCK + round * GROUP + lane;
    let valid = i < params.count;
    var key = 0u;
    if (valid) { key = keysIn[i]; }
    let digit = digitOf(key);
    if (valid) { atomicOr(&holders[digit * 8u + word], bit); }
    workgroupBarrier();
    if (valid) {
      // Lanes before this one with the same digit write first: this keeps the sort stable.
      var place = atomicLoad(&next[digit]);
      for (var w = 0u; w < word; w++) {
        place += countOneBits(atomicLoad(&holders[digit * 8u + w]));
      }
      place += countOneBits(atomicLoad(&holders[digit * 8u + word]) & (bit - 1u));
      keysOut[place] = key;
      valuesOut[place] = valuesIn[i];
    }
    workgroupBarrier();
    if (valid) {
      atomicAdd(&next[digit], 1u);
      atomicStore(&holders[digit * 8u + word], 0u);
    }
    workgroupBarrier();
  }
}
