enum ANEHybridShaders {
    static let source = """
    #include <metal_stdlib>
    using namespace metal;
    using Image = texture2d<float, access::sample>;
    using Read = texture2d<half, access::read>;
    using Write = texture2d<half, access::write>;
    constexpr sampler linearPixel(coord::pixel, address::clamp_to_edge, filter::linear);

    kernel void packFeatures(Read image [[texture(0)]], Read features [[texture(1)]],
                             Write rgb [[texture(2)]], Write encoded [[texture(3)]],
                             uint2 p [[thread_position_in_grid]]) {
        uint2 step(0, rgb.get_height());
        rgb.write(half4(image.read(p).r, image.read(p+step).r, image.read(p+2*step).r, 1), p);
        encoded.write(half4(features.read(p).r, features.read(p+step).r,
                            features.read(p+2*step).r, features.read(p+3*step).r), p);
    }

    // Clamp within each channel, not across adjacent stacked NCHW planes.
    float2 rawCenter(float2 q, uint2 size, uint factor) {
        return clamp(q / float(factor), float2(0.5f), float2(size/factor)-0.5f);
    }
    kernel void prepareBlock(Image rgb0 [[texture(0)]], Image rgb1 [[texture(1)]],
                             Image feat0 [[texture(2)]], Image feat1 [[texture(3)]],
                             Image flow [[texture(4)]], Image raw [[texture(5)]],
                             device half* output [[buffer(0)]], constant uint2& args [[buffer(1)]],
                             uint2 p [[thread_position_in_grid]]) {
        uint s = args.x;
        uint2 size(rgb0.get_width(), rgb0.get_height());
        uint plane = (size.y/s)*args.y;
        device half* dst = output + p.y*args.y+p.x;
        float2 center = (float2(p)+0.5f)*s;
        float4 a=0, b=0, fa=0, fb=0;
        if (s == 16) {
            a=rgb0.sample(linearPixel,center); b=rgb1.sample(linearPixel,center);
            fa=feat0.sample(linearPixel,center); fb=feat1.sample(linearPixel,center);
        } else {
            // align_corners=True backward warp in pixel coordinates. Decimation
            // touches only the four central active pixels (one at full scale).
            uint n = s == 1 ? 1 : 4;
            for (uint k=0; k<n; ++k) {
                float2 q = center + (n==1 ? float2(0) : float2(k%2,k/2)-0.5f);
                float4 d = flow.sample(linearPixel,q);
                a+=rgb0.sample(linearPixel,q+d.xy); b+=rgb1.sample(linearPixel,q+d.zw);
                fa+=feat0.sample(linearPixel,q+d.xy); fb+=feat1.sample(linearPixel,q+d.zw);
            }
            a/=n; b/=n; fa/=n; fb/=n;
            // Reconstruct the previous FP16 state at the same active pixels.
            // The intermediate rounding occurs before bilinear decimation.
            uint prev = 2*s;
            for (uint k=0; k<9; ++k) {
                float value = 0;
                float2 offset(0,(4+k)*(size.y/prev));
                for (uint tap=0; tap<n; ++tap) {
                    float2 pixel = center + (n==1 ? float2(0) : float2(tap%2,tap/2)-0.5f);
                    float2 q = rawCenter(pixel,size,prev);
                    value += float(half(raw.sample(linearPixel,q+offset).r));
                }
                dst[(15+k)*plane] = half(value/n);
            }
            float4 scaled = flow.sample(linearPixel,center)/float(s);
            for (uint k=0; k<4; ++k) dst[(24+k)*plane] = half(scaled[k]);
        }
        for (uint k=0;k<3;++k) { dst[k*plane]=half(a[k]); dst[(3+k)*plane]=half(b[k]); }
        for (uint k=0;k<4;++k) { dst[(6+k)*plane]=half(fa[k]); dst[(10+k)*plane]=half(fb[k]); }
        dst[14*plane]=0.5h;
    }

    kernel void accumulateFlow(Image raw [[texture(0)]], Read previous [[texture(1)]],
                               Write flow [[texture(2)]], Write mask [[texture(3)]],
                               constant uint& s [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
        uint2 size(flow.get_width(),flow.get_height());
        float2 q = rawCenter(float2(p)+0.5f,size,s);
        uint h = size.y/s;
        float4 delta;
        for (uint k=0;k<4;++k) delta[k]=raw.sample(linearPixel,q+float2(0,k*h)).r;
        flow.write(half4(delta*s + (s==16 ? float4(0) : float4(previous.read(p)))),p);
        if (s==1) {
            float logit=raw.read(p+uint2(0,4*h)).r;
            mask.write(half4(1.f/(1.f+exp(-logit))),p);
        }
    }
    """
}
