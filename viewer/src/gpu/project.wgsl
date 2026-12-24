// For every Gaussian: is it visible, where is it on the screen, and what colour is it?
// The constants and equations are those of pipeline/src/worldscan/render/reference.py.

const PIXEL_BLUR = 0.3;
const MIN_ALPHA = 1.0 / 255.0;
const NEAR = 0.01;
const EDGE_MARGIN = 0.3;
const HIDDEN = 0xffffffu; // sorted after every visible Gaussian

struct Camera {
  worldToCamera: mat4x4f,
  position: vec3f,
  count: u32,
  focal: vec2f,
  centre: vec2f,
  size: vec2f,
  coefficients: u32,
  highlighting: u32, // 1 while search results are shown
}
struct Projected {
  centre: vec2f, // pixels
  axisA: vec2f, // one standard deviation along each axis of the ellipse, in pixels
  axisB: vec2f,
  colour: vec2u, // red, green, blue, opacity as 16-bit floats
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> splats: array<array<f32, 10>>;
@group(0) @binding(2) var<storage, read> colours: array<u32>;
@group(0) @binding(3) var<storage, read_write> projected: array<Projected>;
@group(0) @binding(4) var<storage, read_write> keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> values: array<u32>;
// vertex count, instance count, first vertex, first instance
@group(0) @binding(6) var<storage, read_write> drawArguments: array<atomic<u32>, 4>;
@group(0) @binding(7) var<storage, read> highlight: array<u32>; // one bit per Gaussian

fn coefficient(first: u32, k: u32) -> vec3f {
  let at = k * 3u;
  let word = first + at / 2u;
  let a = unpack2x16float(colours[word]);
  let b = unpack2x16float(colours[word + 1u]);
  return select(vec3f(a.y, b.x, b.y), vec3f(a.x, a.y, b.x), at % 2u == 0u);
}

fn colourSeenFrom(index: u32, d: vec3f) -> vec3f {
  let k = camera.coefficients;
  let first = index * ((k * 3u + 1u) / 2u);
  let x = d.x; let y = d.y; let z = d.z;
  var c = 0.5 + 0.28209479177387814 * coefficient(first, 0u);
  if (k >= 4u) {
    c += 0.4886025119029199 * (-y * coefficient(first, 1u) + z * coefficient(first, 2u)
      - x * coefficient(first, 3u));
  }
  if (k >= 9u) {
    c += 1.0925484305920792 * (x * y * coefficient(first, 4u) - y * z * coefficient(first, 5u)
      - x * z * coefficient(first, 7u));
    c += 0.31539156525252005 * (3.0 * z * z - 1.0) * coefficient(first, 6u);
    c += 0.5462742152960396 * (x * x - y * y) * coefficient(first, 8u);
  }
  if (k >= 16u) {
    c += -0.5900435899266435 * y * (3.0 * x * x - y * y) * coefficient(first, 9u);
    c += 2.890611442640554 * x * y * z * coefficient(first, 10u);
    c += -0.4570457994644658 * y * (5.0 * z * z - 1.0) * coefficient(first, 11u);
    c += 0.3731763325901154 * z * (5.0 * z * z - 3.0) * coefficient(first, 12u);
    c += -0.4570457994644658 * x * (5.0 * z * z - 1.0) * coefficient(first, 13u);
    c += 1.445305721320277 * z * (x * x - y * y) * coefficient(first, 14u);
    c += -0.5900435899266435 * x * (x * x - 3.0 * y * y) * coefficient(first, 15u);
  }
  return max(c, vec3f(0.0));
}

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= arrayLength(&keys)) { return; }
  keys[i] = HIDDEN;
  values[i] = i;
  if (i >= camera.count) { return; } // not loaded yet

  let s = splats[i];
  let mean = vec3f(s[0], s[1], s[2]);
  let opacity = s[3];
  let p = (camera.worldToCamera * vec4f(mean, 1.0)).xyz;
  if (p.z <= NEAR || opacity < MIN_ALPHA) { return; }

  let covariance = mat3x3f(s[4], s[5], s[6], s[5], s[7], s[8], s[6], s[8], s[9]);
  let rotation = mat3x3f(
    camera.worldToCamera[0].xyz, camera.worldToCamera[1].xyz, camera.worldToCamera[2].xyz);
  // The Jacobian grows without bound beside the camera, so its slope is limited.
  let margin = EDGE_MARGIN * 0.5 * camera.size / camera.focal;
  let slope = clamp(p.xy / p.z, -camera.centre / camera.focal - margin,
    (camera.size - camera.centre) / camera.focal + margin);
  let scale = camera.focal / p.z;
  let toWorld = transpose(rotation);
  let rowX = toWorld * vec3f(scale.x, 0.0, -scale.x * slope.x);
  let rowY = toWorld * vec3f(0.0, scale.y, -scale.y * slope.y);
  let xx = dot(rowX, covariance * rowX) + PIXEL_BLUR;
  let xy = dot(rowX, covariance * rowY);
  let yy = dot(rowY, covariance * rowY) + PIXEL_BLUR;

  // Axes of the ellipse: eigenvectors of the 2D covariance.
  let middle = 0.5 * (xx + yy);
  let spread = length(vec2f(0.5 * (xx - yy), xy));
  let angle = 0.5 * atan2(2.0 * xy, xx - yy);
  let direction = vec2f(cos(angle), sin(angle));
  let major = sqrt(middle + spread);
  let minor = sqrt(max(middle - spread, PIXEL_BLUR));

  let centre = camera.focal * p.xy / p.z + camera.centre;
  // Beyond this many standard deviations, it adds less than one 8-bit step.
  let reach = sqrt(2.0 * log(opacity / MIN_ALPHA));
  let extent = reach * sqrt(vec2f(xx, yy));
  if (any(centre + extent < vec2f(0.0)) || any(centre - extent > camera.size)) { return; }

  var colour = colourSeenFrom(i, normalize(mean - camera.position));
  if (camera.highlighting == 1u) {
    let grey = vec3f(dot(colour, vec3f(0.2126, 0.7152, 0.0722)));
    let found = ((highlight[i / 32u] >> (i % 32u)) & 1u) == 1u;
    colour = select(0.3 * mix(grey, colour, 0.25), mix(colour, vec3f(1.0, 0.62, 0.1), 0.25), found);
  }
  projected[i] = Projected(centre, direction * major, vec2f(-direction.y, direction.x) * minor,
    vec2u(pack2x16float(colour.rg), pack2x16float(vec2f(colour.b, opacity))));
  // Positive floats sort like integers. Inverted, so that the farthest is drawn first.
  keys[i] = (~bitcast<u32>(p.z)) >> 8u;
  atomicAdd(&drawArguments[1], 1u);
}
