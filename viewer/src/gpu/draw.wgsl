const MIN_ALPHA = 1.0 / 255.0;

struct Projected { centre: vec2f, axisA: vec2f, axisB: vec2f, colour: vec2u }

@group(0) @binding(0) var<uniform> size: vec4f;
@group(0) @binding(1) var<storage, read> projected: array<Projected>;
@group(0) @binding(2) var<storage, read> order: array<u32>;

struct Corner {
  @builtin(position) position: vec4f,
  @location(0) offset: vec2f, // in standard deviations
  @location(1) @interpolate(flat) colour: vec4f,
}

@vertex
fn corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Corner {
  let splat = projected[order[instance]];
  let colour = vec4f(unpack2x16float(splat.colour.x), unpack2x16float(splat.colour.y));
  let sign = vec2f(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
  let offset = sign * sqrt(2.0 * log(max(colour.a / MIN_ALPHA, 1.0)));
  let pixel = splat.centre + offset.x * splat.axisA + offset.y * splat.axisB;
  let clip = pixel / size.xy * 2.0 - 1.0;
  return Corner(vec4f(clip.x, -clip.y, 0.0, 1.0), offset, colour);
}

@fragment
fn blend(in: Corner) -> @location(0) vec4f {
  let alpha = in.colour.a * exp(-0.5 * dot(in.offset, in.offset));
  return select(vec4f(in.colour.rgb * alpha, alpha), vec4f(0.0), alpha < MIN_ALPHA);
}

@group(0) @binding(0) var image: texture_2d<f32>;

@vertex
fn cover(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {
  return vec4f(f32(vertex & 1u) * 4.0 - 1.0, f32(vertex >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment
fn show(@builtin(position) position: vec4f) -> @location(0) vec4f {
  return vec4f(textureLoad(image, vec2i(position.xy), 0).rgb, 1.0);
}
