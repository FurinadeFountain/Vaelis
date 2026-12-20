// Compiled as MSL 4 by Metal4Context. Coordinates are FP32 pixel centers;
// FP16 is used only for model storage and output colors.
enum FlowShaders {
    static let source = """
    #include <metal_stdlib>
    using namespace metal;
    using Image = texture2d<float, access::sample>;
    using Output = texture2d<half, access::write>;
    constexpr sampler pixels(coord::pixel, address::clamp_to_edge, filter::linear);
    struct Grid {
        uint2 native, content, padded;
        uint kind0, full0, kind1, full1;
        float timestep;
        uint reserved;
    };

    float3 decode709(float3 ycbcr, uint full) {
        float3 c = ycbcr * 255.0f - float3(full ? 0 : 16, 128, 128);
        c /= full ? float3(255) : float3(219,224,224);
        return saturate(c.x + float3(1.5748f*c.z, -0.187324f*c.y - 0.468124f*c.z, 1.8556f*c.y));
    }
    float3 unpack422(Image t, uint2 q, uint kind) {
        if (kind == 3) {
            float4 pair = t.read(uint2(q.x/2,q.y));
            return float3(q.x % 2 ? pair.b : pair.r, pair.g, pair.a);
        }
        float2 a = t.read(uint2(q.x & ~1u,q.y)).rg;
        float2 b = t.read(uint2(q.x | 1u,q.y)).rg;
        return float3(q.x % 2 ? b.r : a.r, a.g, b.g);
    }
    float3 color(Image t, Image uv, float2 p, uint kind, uint full, uint2 native) {
        if (!kind) return t.sample(pixels,p).rgb;
        if (kind == 1) return decode709(float3(t.sample(pixels,p).r,
                                        uv.sample(pixels,p * float2(uv.get_width(),uv.get_height()) / float2(native)).rg),full);
        if (kind == 2) return decode709(t.sample(pixels,p).gbr,full);
        float2 q = clamp(p - 0.5f, 0.0f, float2(native-1));
        uint2 lo = uint2(q), hi = min(lo+1,native-1);
        float2 f = fract(q);
        return decode709(mix(mix(unpack422(t,lo,kind),unpack422(t,uint2(hi.x,lo.y),kind),f.x),
                             mix(unpack422(t,uint2(lo.x,hi.y),kind),unpack422(t,hi,kind),f.x),f.y),full);
    }

    half3 preprocessPixel(Image t, Image uv, constant Grid& g, uint2 p) {
        if (any(p >= g.content)) return half3(0);
        float2 ratio = float2(g.native) / float2(g.content);
        float2 center = (float2(p) + 0.5f) * ratio;
        if (all(ratio <= 2.01f))
            return half3(saturate(color(t,uv,center,g.kind0,g.full0,g.native)));

        // Quarter-cell taps give separable [3/8,1/4,3/8] at 3:1 and an
        // exact 4x4 box at 4:1. Accumulate in float before model quantization.
        float2 d = 0.25f * ratio, limit = float2(g.native) - 0.5f;
        float2 lo = clamp(center - d, 0.5f, limit), hi = clamp(center + d, 0.5f, limit);
        float3 rgb = color(t,uv,lo,g.kind0,g.full0,g.native)
                   + color(t,uv,float2(hi.x,lo.y),g.kind0,g.full0,g.native)
                   + color(t,uv,float2(lo.x,hi.y),g.kind0,g.full0,g.native)
                   + color(t,uv,hi,g.kind0,g.full0,g.native);
        return half3(saturate(0.25f * rgb));
    }
    kernel void prepTensor(Image t [[texture(0)]], Image uv [[texture(1)]],
                           constant Grid& g [[buffer(0)]], device half* dst [[buffer(1)]],
                           uint2 p [[thread_position_in_grid]]) {
        half3 rgb = preprocessPixel(t,uv,g,p);
        uint i = p.y*g.padded.x+p.x, n = g.padded.x*g.padded.y;
        dst[i] = rgb.r; dst[i+n] = rgb.g; dst[i+2*n] = rgb.b;
    }
    kernel void prepSurface(Image t [[texture(0)]], Image uv [[texture(1)]], Output dst [[texture(2)]],
                            constant Grid& g [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
        half3 rgb = preprocessPixel(t,uv,g,p);
        for (uint c=0; c<3; ++c) dst.write(half4(rgb[c]),p+uint2(0,c*g.padded.y));
    }
    kernel void packTensor(device const half* f [[buffer(1)]], device const half* m [[buffer(2)]],
                           Output flow [[texture(0)]], Output mask [[texture(1)]], uint2 p [[thread_position_in_grid]]) {
        uint i = p.y*flow.get_width()+p.x, n = flow.get_width()*flow.get_height();
        flow.write(half4(f[i], f[i+n], f[i+2*n], f[i+3*n]),p);
        mask.write(half4(m[i]),p);
    }
    kernel void packSurface(texture2d<half,access::read> f [[texture(2)]], texture2d<half,access::read> m [[texture(3)]],
                            Output flow [[texture(0)]], Output mask [[texture(1)]], uint2 p [[thread_position_in_grid]]) {
        uint2 step = uint2(0,flow.get_height());
        flow.write(half4(f.read(p).r, f.read(p+step).r, f.read(p+2*step).r, f.read(p+3*step).r),p);
        mask.write(m.read(p),p);
    }
    kernel void synthetic(constant float4& offsets [[buffer(1)]], constant float& weight [[buffer(2)]],
                          Output flow [[texture(0)]], Output mask [[texture(1)]], uint2 p [[thread_position_in_grid]]) {
        flow.write(half4(offsets),p); mask.write(half4(weight),p);
    }
    // Reduce one packed vote per lane, then one per SIMD group. Only the
    // first lane of each 32x8 (or partial edge) group touches device atomics.
    inline void accumulateHealth(float4 offsets, device atomic_uint* counts, threadgroup uint* partial,
                                 uint simd, uint lane, uint simds, uint cells) {
        float speed = length(offsets.xy) + length(offsets.zw);
        float mismatch = length(offsets.xy + offsets.zw);
        uint vote = uint(speed >= 96.0f) + (uint(speed >= 24.0f && mismatch >= 0.40f * speed) << 16);
        uint subtotal = simd_sum(vote);
        if (lane == 0) partial[simd] = subtotal;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0) {
            uint sum = simd_sum(lane < simds ? partial[lane] : 0u);
            if (lane == 0) {
                atomic_fetch_add_explicit(counts, cells, memory_order_relaxed);
                if (sum & 65535u) atomic_fetch_add_explicit(counts+1, sum & 65535u, memory_order_relaxed);
                if (sum >> 16) atomic_fetch_add_explicit(counts+2, sum >> 16, memory_order_relaxed);
            }
        }
    }
    // A bilinear lookup of these four upper bounds cannot underestimate the
    // flow span of their shared cell: every 3x3 stencil contains that cell.
    // Pack the bound with the original mask so smooth warp pixels need no
    // additional texture reads. Ignore model padding at the content edges.
    inline float4 packBoundary(Image flow, Image mask, Output packed, constant Grid& g, uint2 pixel) {
        float4 center = flow.read(pixel), low = center, high = center;
        float4 scale = (float2(g.native) / float2(g.content)).xyxy;
        int2 limit = int2(g.content) - 1;
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                uint2 tap = uint2(clamp(int2(pixel) + int2(x,y), int2(0), limit));
                float4 f = flow.read(tap);
                low = min(low, f);
                high = max(high, f);
            }
        }
        float4 span = (high - low) * scale;
        float bound = max(max(span.x, span.y), max(span.z, span.w));
        packed.write(half4(half(mask.read(pixel).r), half(min(bound, 65504.0f)), 0, 0), pixel);
        return center * scale;
    }
    kernel void prepareBoundaryMask(Image flow [[texture(4)]], Image mask [[texture(5)]],
                                    Output packed [[texture(7)]], constant Grid& g [[buffer(0)]],
                                    device atomic_uint* counts [[buffer(2)]], uint2 pixel [[thread_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                    uint simds [[simdgroups_per_threadgroup]], uint2 size [[threads_per_threadgroup]]) {
        threadgroup uint partial[32];
        accumulateHealth(packBoundary(flow, mask, packed, g, pixel), counts, partial, simd, lane, simds, size.x * size.y);
    }

    struct HUDProtectionParams {
        uint count, guardEnabled;
        float threshold, edgeBoost, feather;
        float4 bounds[8];
    };

    float rectangleProtection(float2 p, constant HUDProtectionParams& hud) {
        float nearest = INFINITY;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            if (i >= hud.count) break;
            float4 box = hud.bounds[i];
            float2 outside = max(box.xy - p, p - box.zw);
            nearest = min(nearest, max(outside.x, outside.y));
        }
        // Full weight inside, feather outward in native pixels. Thin masks
        // retain a sharp core even when narrower than the requested feather.
        return hud.feather > 0 ? 1 - smoothstep(0.0f, hud.feather, nearest) : float(nearest <= 0);
    }

    float channelMax(float3 v) { return max(v.x, max(v.y, v.z)); }

    // Screen-space contrast must persist in the same channel and direction.
    // Two diagonals sample both sides of a native-size glyph, even on its flat fill.
    float stationaryContrast(Image a, Image auv, Image b, Image buv, float2 p,
                             float3 raw0, float3 raw1, uint kind0, uint kind1, constant Grid& g) {
        float strongest = 0;
        for (uint i = 0; i < 4; ++i) {
            float2 axis = i < 2 ? float2(8,2) : float2(2,-8);
            float2 tap = p + (i % 2 == 0 ? axis : -axis);
            float3 d0 = raw0 - color(a,auv,tap,kind0,g.full0,g.native);
            float3 d1 = raw1 - color(b,buv,tap,kind1,g.full1,g.native);
            strongest = max(strongest,channelMax(min(abs(d0),abs(d1)) - abs(d0-d1)));
        }
        return strongest;
    }

    // A 32px translation sweeps up to 8px from the midpoint at 4x. The
    // one-cell bound can miss the outer part of that band. Dilate it only
    // for non-midpoint occlusions; the shared mask and 2x path stay unchanged.
    constant float transportReach = 8.0f;
    constant int2 axes[4] = {int2(-1,0), int2(1,0), int2(0,-1), int2(0,1)};

    // Background with zero flow is itself a fixed point, even when another
    // layer moves over it. Probe for a second root along the incoming motion;
    // use a crisp cell at the projected midpoint so a mixed edge cannot invent
    // a velocity. The caller checks both reprojection and endpoint agreement.
    float4 incomingLayer(Image flow, float2 p, float phase, float2 ratio, constant Grid& g,
                         thread float2& m, thread float2& qM) {
        float2 shift = 0;
        float best = 0;
        int2 limit = int2(g.content) - 1;
        for (uint i = 0; i < 4; ++i) {
            float2 axis = float2(axes[i]);
            int2 tap = clamp(int2((p + axis * transportReach) / ratio), int2(0), limit);
            float4 f = flow.read(uint2(tap));
            float2 delta = -phase * (f.zw - f.xy) * ratio;
            float score = dot(delta, axis);
            if (score > best) { best = score; shift = delta; }
        }
        m = clamp(p + shift, 0.5f, float2(g.native) - 0.5f);
        uint2 cell = min(uint2(m / ratio), g.content - 1);
        qM = float2(cell) + 0.5f;
        return flow.read(cell) * ratio.xyxy;
    }

    // Specialize common homogeneous inputs so texture reads do not carry
    // every packed-422 decoder through the protected warp.
    constant uint warpKind [[function_constant(0)]];
    kernel void warp(Image a [[texture(0)]], Image auv [[texture(1)]], Image b [[texture(2)]], Image buv [[texture(3)]],
                     Image flow [[texture(4)]], Image mask [[texture(7)]], Output out [[texture(6)]],
                     constant Grid& g [[buffer(0)]], constant HUDProtectionParams& hud [[buffer(1)]],
                     uint2 pixel [[thread_position_in_grid]]) {
        uint kind0 = warpKind != UINT_MAX ? warpKind : g.kind0;
        uint kind1 = warpKind != UINT_MAX ? warpKind : g.kind1;
        float2 p = float2(pixel) + 0.5f;
        float protect = hud.count ? rectangleProtection(p,hud) : 0;
        if (simd_all(protect >= 1)) {
            out.write(half4(half3(color(b,buv,p,kind1,g.full1,g.native)),1),pixel);
            return;
        }
        float2 ratio = float2(g.native) / float2(g.content);
        float2 q = clamp(p / ratio, 0.5f, float2(g.content) - 0.5f);
        float4 offsets = flow.sample(pixels,q) * ratio.xyxy;
        float t = clamp(g.timestep, 0.001f, 0.999f);
        float2 off0 = offsets.xy * (2.0f * t);
        float2 off1 = offsets.zw * (2.0f * (1.0f - t));
        float3 older = color(a,auv,p+off0,kind0,g.full0,g.native);
        float3 newer = color(b,buv,p+off1,kind1,g.full1,g.native);
        float2 maskAndBound = mask.sample(pixels,q).rg;
        // Screen-space HUD samples do not depend on the flow lookup.
        float3 raw1 = 0, raw0 = 0;
        if (hud.count || hud.guardEnabled) raw1 = color(b,buv,p,kind1,g.full1,g.native);
        if (hud.guardEnabled) raw0 = color(a,auv,p,kind0,g.full0,g.native);
        float olderWeight = maskAndBound.r;
        if (maskAndBound.g >= 2.0f) {
            uint2 low = uint2(floor(q - 0.5f)), high = min(low + 1, g.content - 1);
            uint2 corner[4] = {low, uint2(high.x,low.y), uint2(low.x,high.y), high};
            float4 field[4], minimum = INFINITY, maximum = -INFINITY;
            for (uint i = 0; i < 4; ++i) {
                field[i] = flow.read(corner[i]) * ratio.xyxy;
                minimum = min(minimum, field[i]);
                maximum = max(maximum, field[i]);
            }
            float4 extent = maximum - minimum;
            float span = max(max(extent.x,extent.y), max(extent.z,extent.w));
            if (span >= 2.0f) {
                // Give the four crisp fields spatial support within this cell.
                // A corner entering or leaving at a cell boundary has zero weight.
                float2 s = fract(q - 0.5f);
                float4 prior = float4((1-s.x)*(1-s.y), s.x*(1-s.y), (1-s.x)*s.y, s.x*s.y);
                float linearError = dot(abs(older - newer), float3(1.0f/3));
                float error[4], best = linearError;
                for (uint i = 0; i < 4; ++i) {
                    float3 c0 = color(a,auv,p + field[i].xy * (2*t),kind0,g.full0,g.native);
                    float3 c1 = color(b,buv,p + field[i].zw * (2*(1-t)),kind1,g.full1,g.native);
                    error[i] = dot(abs(c0 - c1), float3(1.0f/3));
                    if (prior[i] > 0) best = min(best, error[i]);
                }
                const float tau = 0.025f;
                float total = exp((best - linearError) / tau);
                float4 fieldSum = total * offsets;
                float maskSum = total * olderWeight;
                for (uint i = 0; i < 4; ++i) {
                    if (prior[i] == 0) continue;
                    float weight = 4 * prior[i] * exp((best - error[i]) / tau);
                    fieldSum += weight * field[i];
                    maskSum += weight * mask.read(corner[i]).r;
                    total += weight;
                }
                float snap = smoothstep(2.0f, 5.0f, span);
                offsets = mix(offsets, fieldSum / total, snap);
                olderWeight = mix(olderWeight, maskSum / total, snap);
                off0 = offsets.xy * (2*t);
                off1 = offsets.zw * (2*(1-t));
                older = color(a,auv,p+off0,kind0,g.full0,g.native);
                newer = color(b,buv,p+off1,kind1,g.full1,g.native);
            }
        }
        if (t != 0.5f) {
            float baseline = channelMax(abs(older - newer));
            // Probe beyond the cell only when the mask favors one endpoint
            // by more than 3:1 and the two source samples actually disagree.
            if (maskAndBound.g < 2.0f && abs(olderWeight - 0.5f) > 0.25f && baseline > 0.12f) {
                for (uint i = 0; i < 4; ++i) {
                    float2 tap = q + float2(axes[i]) * transportReach / ratio;
                    maskAndBound.g = max(maskAndBound.g, mask.sample(pixels,tap).g);
                }
            }
            if (maskAndBound.g >= 2.0f && baseline > 0) {
                // Invert the midpoint-to-target map. Keep the snapped warp as
                // the reference in folds, where a root need not exist or be unique.
                float phase = t - 0.5f;
                float2 m = p, qM = q;
                float4 fM = offsets;
                for (uint i = 0; i < 2; ++i) {
                    m = clamp(p - phase * (fM.zw - fM.xy), 0.5f, float2(g.native) - 0.5f);
                    qM = clamp(m / ratio, 0.5f, float2(g.content) - 0.5f);
                    fM = flow.sample(pixels,qM) * ratio.xyxy;
                }
                float err = length(m + phase * (fM.zw - fM.xy) - p);
                if (baseline > 0.12f && (err > 1.5f || length(m - p) < 0.5f)) {
                    fM = incomingLayer(flow,p,phase,ratio,g,m,qM);
                    err = length(m + phase * (fM.zw - fM.xy) - p);
                }
                if (err <= 1.5f) {
                    float3 c0 = color(a,auv,m + fM.xy,kind0,g.full0,g.native);
                    float3 c1 = color(b,buv,m + fM.zw,kind1,g.full1,g.native);
                    // Repeated textures can tie across layers. Keep the
                    // original mask and taps unless the match improves.
                    if (channelMax(abs(c0 - c1)) < baseline) {
                        offsets = fM;
                        off0 = (m - p) + fM.xy;
                        off1 = (m - p) + fM.zw;
                        older = c0;
                        newer = c1;
                        olderWeight = mask.sample(pixels,qM).r;
                    }
                }
            }
        }
        float w0 = olderWeight * (1.0f - t);
        float w1 = (1.0f - olderWeight) * t;
        float temporalWeight = t == 0.5f ? olderWeight : w0 / max(w0 + w1, 1e-6f);
        float ambiguity = 4.0f * temporalWeight * (1.0f - temporalWeight);
        float disagreement = channelMax(abs(older - newer));

        // Test the original midpoint field; scaling each half to a different
        // phase would falsely classify even a rigid pan as a disocclusion.
        float olderMix = temporalWeight;
        float2 residual = offsets.xy + offsets.zw;
        // The disocclusion weight is identically zero below the color
        // threshold or for a symmetric translation. Avoid normalizing the
        // vectors in those regions; keep the usual soft onset elsewhere.
        if (disagreement > 0.12f && any(residual != 0) && ambiguity > 0) {
            float len0 = length(offsets.xy), len1 = length(offsets.zw);
            float speed = len0 + len1;
            float invSpeed = 1.0f / max(speed, 1.0f);
            float asymmetry = length(residual) * invSpeed;
            float confidence = smoothstep(1.5f, 6.0f, speed) * smoothstep(0.35f, 0.85f, asymmetry)
                             * smoothstep(0.12f, 0.35f, disagreement) * ambiguity;
            float preference = (len1 - len0) * invSpeed + 0.5f * (0.5f - t);
            olderMix = mix(temporalWeight, smoothstep(-0.04f, 0.16f, preference), confidence);
        }
        float3 blended = mix(newer, older, olderMix);
        if (hud.count || hud.guardEnabled) {
            if (hud.guardEnabled) {
                float rectangle = protect;
                float diff = channelMax(abs(raw0 - raw1));
                float motion = max(dot(off0,off0), dot(off1,off1));
                // Isolated pixel matches require tighter agreement than
                // a locally coherent edge supported by multiple samples.
                float threshold = min(hud.threshold, 0.015f);
                bool staticCandidate = diff < threshold;
                // A displaced overlay must introduce a conspicuous source
                // disagreement before it warrants second-source inspection.
                float repairFloor = max(threshold, 0.10f);
                bool needsTest = staticCandidate ? any(blended != raw1) : disagreement > repairFloor;
                if (motion > 0.25f && needsTest) {
                    // Temporal agreement at the two displaced taps distinguishes
                    // static artwork surrounded by motion from a repeated flat
                    // pattern whose entire neighborhood agrees at both endpoints.
                    float3 atOlder = color(b,buv,p+off0,kind1,g.full1,g.native);
                    float3 atNewer = color(a,auv,p+off1,kind0,g.full0,g.native);
                    float moving0 = smoothstep(0.0f,threshold,channelMax(abs(atOlder-older)));
                    float moving1 = smoothstep(0.0f,threshold,channelMax(abs(atNewer-newer)));
                    if (staticCandidate) {
                        // Spatial contrast along the local flow footprint; works
                        // inside thicker glyphs without sampling a lower-res UI.
                        float edge = max(channelMax(abs(raw1-atOlder)),channelMax(abs(raw1-newer)));
                        float contrast = smoothstep(0.01f, mix(0.25f,0.04f,hud.edgeBoost),edge);
                        float agreement = 1 - smoothstep(0.0f,threshold,diff);
                        protect = max(protect, agreement * smoothstep(0.25f,4.0f,motion)
                                               * contrast * max(moving0,moving1));
                    } else {
                        // If only one displaced tap hits a static overlay, the
                        // opposite source still contains the moving background.
                        // Retain confident model occlusions; only an ambiguous
                        // blend can produce a double image from these two taps.
                        // Enter repair continuously at both early-out boundaries:
                        // a one-ULP temporal difference must not switch the tap.
                        float confidence = smoothstep(threshold,2 * threshold,diff)
                                         * smoothstep(repairFloor, 2 * repairFloor, disagreement);
                        float repair = ambiguity * confidence * smoothstep(0.25f,4.0f,motion);
                        blended = mix(blended,newer,repair * saturate(moving1-moving0));
                        blended = mix(blended,older,repair * saturate(moving0-moving1));
                    }
                }
                // With long warps both taps can miss a stationary glyph. Compare
                // an 8×4 patch in screen coordinates and at the predicted
                // displacement. Agreement of local contrast also survives
                // MJPEG ringing and translucent text over a moving background.
                float2 travel = offsets.xy - offsets.zw;
                float2 lo = min(p+travel,min(p+off0,p+off1)), hi = max(p+travel,max(p+off0,p+off1));
                bool interior = all(lo >= 0.5f) && all(hi <= float2(g.native)-0.5f);
                // A featureless tile has no screen-locked contour. Skip it unless
                // an isolated pixel already has independent evidence of an overlay.
                bool detail = any(raw1 != simd_broadcast_first(raw1)) || protect > rectangle;
                if (simd_sum(uint(diff < 2 * hud.threshold && motion > 16)) >= 4 &&
                    simd_any(detail) && simd_sum(uint(interior)) == 32) {
                    float2 light = float2(dot(raw0,float3(0.21f,0.72f,0.07f)),
                                          dot(raw1,float3(0.21f,0.72f,0.07f)));
                    // Compare diagonally across two rows and two columns.
                    float2 slope = light - simd_shuffle_xor(light, 18);
                    float aligned = min(abs(slope.x),abs(slope.y)) - abs(slope.x-slope.y);
                    float displacedDiff = channelMax(abs(color(a,auv,p+travel,kind0,g.full0,g.native) - raw1));
                    float3 stats = simd_sum(float3(min(diff,0.15f), min(max(disagreement,displacedDiff),0.3f),
                                                   clamp(aligned,-0.25f,0.25f))) / 32.0f;
                    float edge = smoothstep(0.004f,0.035f,stats.z);
                    float stable = max(edge, 1 - smoothstep(hud.threshold,2 * hud.threshold,min(diff,stats.x)));
                    float advantage = smoothstep(0.003f,0.025f,stats.y - stats.x);
                    float trust = 1 - smoothstep(hud.threshold,3 * hud.threshold,stats.x);
                    // A stationary neighbor is not evidence that this pixel is stationary.
                    float pixelStable = 1.0f - smoothstep(hud.threshold, 2.5f * hud.threshold, diff);
                    float longWarp = smoothstep(16.0f,36.0f,motion);
                    float candidate = max(protect,pixelStable * stable * max(trust,edge) * advantage * longWarp);
                    // For translucent contours compare the two screen samples at
                    // time t, rather than copying the newer color from a tile.
                    float fitGain = max(displacedDiff,disagreement) - diff;
                    float edgeMix = longWarp * smoothstep(hud.threshold,2*hud.threshold,fitGain);
                    if ((candidate > rectangle || edgeMix > 0) && any(blended != raw1)) {
                        float contrast = stationaryContrast(a,auv,b,buv,p,raw0,raw1,kind0,kind1,g);
                        float support = smoothstep(hud.threshold,2.5f*hud.threshold,contrast);
                        protect = max(rectangle,candidate * support);
                        float edgeFit = smoothstep(max(2*hud.threshold,diff),max(4*hud.threshold,2*diff),contrast);
                        blended = mix(blended,mix(raw0,raw1,t),edgeFit*edgeMix);
                    }
                }
            }
            blended = mix(blended,raw1,protect);
        }
        out.write(half4(half3(blended),1),pixel);
    }
    """
}
