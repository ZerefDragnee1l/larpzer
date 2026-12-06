//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        let min_lod = finite_lod(self.min_lod, 0.0);
        // Without a mip filter the console clamps sampling to `min_lod`.
        let max_lod = if self.mip == 0 {
            min_lod
        } else {
            finite_lod(self.max_lod, min_lod).max(min_lod)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: address_mode(self.address[0]),
            AddressV: address_mode(self.address[1]),
            AddressW: address_mode(self.address[2]),
            MipLODBias: if self.bias.is_nan() {
                0.0
            } else {
                self.bias.clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
            },
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: if reduction == 1 {
                D3D12_COMPARISON_FUNC(self.compare as i32)
            } else {
                D3D12_COMPARISON_FUNC_NEVER
            },
            BorderColor: self.border,
            MinLOD: min_lod,
            MaxLOD: max_lod,
        }
    }
}

/// Maps a console address mode (`1..=5`) to host D3D12, falling back to `CLAMP`.
fn address_mode(mode: u32) -> D3D12_TEXTURE_ADDRESS_MODE {
    match mode {
        1..=5 => D3D12_TEXTURE_ADDRESS_MODE(mode as i32),
        _ => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    }
}

/// Sanitizes an LOD bound for D3D12, substituting `fallback` for `NaN` and clamping infinities.
fn finite_lod(value: f32, fallback: f32) -> f32 {
    if value.is_nan() {
        fallback
    } else {
        value.clamp(-D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX)
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_fields() -> Fields {
        Fields {
            mag: 1,
            min: 1,
            mip: 2,
            mode: 0,
            address: [1, 2, 3],
            anisotropy: 4,
            compare: 0,
            min_lod: 0.0,
            max_lod: 8.0,
            bias: 0.0,
            border: [0.0; 4],
        }
    }

    #[test]
    fn address_modes_clamp_out_of_range_to_clamp() {
        let mut f = base_fields();
        f.address = [0, 5, 6];
        let desc = f.host();
        assert_eq!(desc.AddressU.0, D3D12_TEXTURE_ADDRESS_MODE_CLAMP.0);
        assert_eq!(desc.AddressV.0, 5);
        assert_eq!(desc.AddressW.0, D3D12_TEXTURE_ADDRESS_MODE_CLAMP.0);
    }

    #[test]
    fn lod_and_bias_sanitize_nan_and_infinities() {
        let mut f = base_fields();
        f.min_lod = f32::NAN;
        f.max_lod = f32::INFINITY;
        f.bias = f32::NAN;
        let desc = f.host();
        assert_eq!(desc.MinLOD, 0.0);
        assert_eq!(desc.MaxLOD, D3D12_FLOAT32_MAX);
        assert_eq!(desc.MipLODBias, 0.0);

        f.min_lod = 5.0;
        f.max_lod = 2.0;
        f.bias = -100.0;
        let desc = f.host();
        assert_eq!(desc.MinLOD, 5.0);
        assert_eq!(desc.MaxLOD, 5.0);
        assert_eq!(desc.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);

        f.bias = 100.0;
        f.mip = 0;
        f.max_lod = 12.0;
        let desc = f.host();
        assert_eq!(desc.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
        assert_eq!(desc.MaxLOD, 5.0);
    }

    #[test]
    fn comparison_func_is_gated_on_comparison_reduction() {
        let mut f = base_fields();
        f.compare = 4; // LESS_EQUAL
        let cmp = f.host();
        assert_eq!(cmp.ComparisonFunc.0, 4);
        assert_eq!((cmp.Filter.0 >> 7) & 3, 1);

        // Min/max reduction disables ComparisonFunc even if compare was set.
        f.mode = 1;
        let min_red = f.host();
        assert_eq!((min_red.Filter.0 >> 7) & 3, 2);
        assert_eq!(min_red.ComparisonFunc.0, D3D12_COMPARISON_FUNC_NEVER.0);

        // Plain sampler (compare == 0 or 8) keeps NEVER.
        f.mode = 0;
        f.compare = 0;
        assert_eq!(f.host().ComparisonFunc.0, D3D12_COMPARISON_FUNC_NEVER.0);
    }
}
