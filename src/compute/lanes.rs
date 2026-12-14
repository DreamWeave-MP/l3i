//! Vectors of `f32` that an elementwise loop is written over once and compiled for each width.
//!
//! Every operation gives in each lane exactly what the same operation on one `f32` gives, so a loop's
//! result does not depend on which widths its length was split into. The one exception is which NaN
//! comes out, which no kernel promises: [`super::kernels`] looks for any and makes it the one NaN.
//!
//! The intrinsics need the instructions they name. A [`Lanes`] value is only made by an unsafe function
//! whose caller has shown the host has them, so holding one is the proof, and arithmetic on it is safe.
//! These functions are `inline(always)` and have no target features of their own: they compile to single
//! instructions inside a loop that has the features, and only such loops use them.
#![allow(clippy::inline_always)]
use super::kernels::{Element, relu};

/// [`Lanes::COUNT`] values of one operation.
pub(super) trait Lanes: Copy {
    const COUNT: usize;
    /// # Safety
    ///
    /// The host has this type's instructions, and `from` is valid for reading [`Self::COUNT`] elements.
    unsafe fn load(from: *const Element) -> Self;
    /// # Safety
    ///
    /// The host has this type's instructions.
    unsafe fn splat(value: f32) -> Self;
    /// # Safety
    ///
    /// `to` is valid for writing [`Self::COUNT`] elements.
    unsafe fn store(self, to: *mut Element);
    fn add(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    /// `self * x + y`, rounded once. Only loops for a host that can do so in one instruction ask.
    fn mul_add(self, x: Self, y: Self) -> Self;
    /// Zero in place of a value at most zero. NaN stays.
    fn relu(self) -> Self;
    /// A mark in each lane where either side is NaN. Marks are for [`Lanes::or`] and [`Lanes::any`].
    fn unordered(self, other: Self) -> Self;
    /// Every mark in either.
    fn or(self, other: Self) -> Self;
    /// Not zero if any lane is marked.
    fn any(self) -> u32;
    /// `of` each lane's value, `x` and `y`: an operation by its definition on one `f32`. A loop compiled
    /// with this type's instructions does the lanes together where they can do what `of` does.
    #[inline(always)]
    fn each(self, x: Self, y: Self, of: impl Fn(f32, f32, f32) -> f32) -> Self {
        const MOST: usize = 8;
        const { assert!(Self::COUNT <= MOST) };
        let (mut values, mut xs, mut ys) = ([[0; 4]; MOST], [[0; 4]; MOST], [[0; 4]; MOST]);
        // SAFETY: each array is at least `COUNT` elements, and a value exists, so the host has the
        // instructions.
        unsafe {
            self.store(values.as_mut_ptr());
            x.store(xs.as_mut_ptr());
            y.store(ys.as_mut_ptr());
        }
        for lane in 0..Self::COUNT {
            let [value, x, y] = [values[lane], xs[lane], ys[lane]].map(f32::from_le_bytes);
            values[lane] = of(value, x, y).to_le_bytes();
        }
        // SAFETY: as above.
        unsafe { Self::load(values.as_ptr()) }
    }
}

/// One lane, for the last of an odd length.
#[derive(Clone, Copy)]
pub(super) struct One(f32);
impl Lanes for One {
    const COUNT: usize = 1;
    #[inline(always)]
    unsafe fn load(from: *const Element) -> Self {
        // SAFETY: the caller's. An `Element` needs no alignment.
        Self(f32::from_le_bytes(unsafe { *from }))
    }
    #[inline(always)]
    unsafe fn splat(value: f32) -> Self {
        Self(value)
    }
    #[inline(always)]
    unsafe fn store(self, to: *mut Element) {
        // SAFETY: the caller's. An `Element` needs no alignment.
        unsafe { *to = self.0.to_le_bytes() };
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Self(self.0 * other.0)
    }
    #[inline(always)]
    fn mul_add(self, x: Self, y: Self) -> Self {
        Self(self.0.mul_add(x.0, y.0))
    }
    #[inline(always)]
    fn relu(self) -> Self {
        Self(relu(self.0))
    }
    #[inline(always)]
    fn unordered(self, other: Self) -> Self {
        Self(f32::from_bits(u32::from(self.0.is_nan() | other.0.is_nan())))
    }
    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(f32::from_bits(self.0.to_bits() | other.0.to_bits()))
    }
    #[inline(always)]
    fn any(self) -> u32 {
        self.0.to_bits()
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) mod x86 {
    use super::{Element, Lanes};
    use std::arch::x86_64::{
        __m128, __m256, _CMP_LE_OQ, _CMP_UNORD_Q, _mm_add_ps, _mm_andnot_ps, _mm_castps_si128, _mm_castsi128_ps,
        _mm_cmple_ps, _mm_cmpunord_ps, _mm_fmadd_ps, _mm_load_ss, _mm_loadl_epi64, _mm_loadu_ps, _mm_movehl_ps,
        _mm_movelh_ps, _mm_movemask_ps, _mm_mul_ps, _mm_or_ps, _mm_set1_ps, _mm_setzero_ps, _mm_store_ss,
        _mm_storel_epi64, _mm_storeu_ps, _mm256_add_ps, _mm256_andnot_ps, _mm256_castps256_ps128, _mm256_cmp_ps,
        _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_maskload_ps,
        _mm256_movemask_ps, _mm256_mul_ps, _mm256_or_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    /// Implements [`Lanes`] for one register type. `$fused` is the multiply-add, for a type whose
    /// instructions include it.
    macro_rules! lanes {
        ($(#[$about:meta])* $name:ident, $register:ty, $count:literal, $mask:literal, {
            load: $load:path, store: $store:path, splat: $splat:path, zero: $zero:path, add: $add:path,
            mul: $mul:path, fused: $fused:path, le: $le:path, andnot: $andnot:path, unordered: $unordered:path,
            or: $or:path, movemask: $movemask:path $(,)?
        }) => {
            $(#[$about])*
            #[derive(Clone, Copy)]
            pub(in crate::compute) struct $name($register);
            impl Lanes for $name {
                const COUNT: usize = $count;
                #[inline(always)]
                unsafe fn load(from: *const Element) -> Self {
                    // SAFETY: the caller's. The load needs no alignment.
                    Self(unsafe { $load(from.cast()) })
                }
                #[inline(always)]
                unsafe fn splat(value: f32) -> Self {
                    // SAFETY: the caller's.
                    Self(unsafe { $splat(value) })
                }
                #[inline(always)]
                unsafe fn store(self, to: *mut Element) {
                    // SAFETY: the caller's. The store needs no alignment.
                    unsafe { $store(to.cast(), self.0) };
                }
                #[inline(always)]
                fn add(self, other: Self) -> Self {
                    // SAFETY: a value exists, so the host has its instructions.
                    Self(unsafe { $add(self.0, other.0) })
                }
                #[inline(always)]
                fn mul(self, other: Self) -> Self {
                    // SAFETY: as for `add`.
                    Self(unsafe { $mul(self.0, other.0) })
                }
                #[inline(always)]
                fn mul_add(self, x: Self, y: Self) -> Self {
                    // SAFETY: as for `add`.
                    Self(unsafe { $fused(self.0, x.0, y.0) })
                }
                #[inline(always)]
                fn relu(self) -> Self {
                    // Ordered: NaN is not at most zero, so it is kept, as the scalar comparison keeps it.
                    // SAFETY: as for `add`.
                    Self(unsafe { $andnot($le(self.0, $zero()), self.0) })
                }
                #[inline(always)]
                fn unordered(self, other: Self) -> Self {
                    // SAFETY: as for `add`.
                    Self(unsafe { $unordered(self.0, other.0) })
                }
                #[inline(always)]
                fn or(self, other: Self) -> Self {
                    // SAFETY: as for `add`.
                    Self(unsafe { $or(self.0, other.0) })
                }
                #[inline(always)]
                #[allow(clippy::cast_sign_loss)] // A mask of at most eight bits.
                fn any(self) -> u32 {
                    // SAFETY: as for `add`.
                    (unsafe { $movemask(self.0) }) as u32 & $mask
                }
            }
        };
    }
    /// Stands in for the multiply-add of a type without one: no strict loop asks for it.
    ///
    /// # Safety
    ///
    /// None needed: it is unsafe as the instructions it stands for are.
    unsafe fn unfused<T>(_: T, _: T, _: T) -> T {
        unreachable!("only a loop for a host with fused multiply-adds fuses")
    }
    /// The low half of a register, read and written as its two elements alone. The high half is not any
    /// element, and what is computed there is neither stored nor looked at.
    ///
    /// # Safety
    ///
    /// `from` is valid for reading two elements.
    #[inline(always)]
    unsafe fn load_two(from: *const f32) -> __m128 {
        // SAFETY: the caller's. SSE2 is part of x86-64, and this reads eight bytes of any alignment.
        unsafe { _mm_castsi128_ps(_mm_loadl_epi64(from.cast())) }
    }
    /// # Safety
    ///
    /// `to` is valid for writing two elements.
    #[inline(always)]
    unsafe fn store_two(to: *mut f32, value: __m128) {
        // SAFETY: the caller's. SSE2 is part of x86-64, and this writes eight bytes of any alignment.
        unsafe { _mm_storel_epi64(to.cast(), _mm_castps_si128(value)) };
    }
    /// Three elements in the low lanes of a register, read and written as those alone, as for two.
    ///
    /// # Safety
    ///
    /// `from` is valid for reading three elements.
    #[inline(always)]
    unsafe fn load_three(from: *const f32) -> __m128 {
        // SAFETY: the caller's. SSE2 is part of x86-64, and neither load needs alignment.
        unsafe { _mm_movelh_ps(load_two(from), _mm_load_ss(from.add(2))) }
    }
    /// # Safety
    ///
    /// `to` is valid for writing three elements.
    #[inline(always)]
    unsafe fn store_three(to: *mut f32, value: __m128) {
        // SAFETY: the caller's. SSE2 is part of x86-64, and neither store needs alignment.
        unsafe {
            store_two(to, value);
            _mm_store_ss(to.add(2), _mm_movehl_ps(value, value));
        }
    }
    /// Five to seven elements in the low lanes of a wide register, as for two.
    ///
    /// # Safety
    ///
    /// The host has AVX, and `from` is valid for reading `COUNT` elements, which is five to seven.
    #[inline(always)]
    unsafe fn load_part<const COUNT: usize>(from: *const f32) -> __m256 {
        const WINDOW: [i32; 11] = [-1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0];
        // SAFETY: the caller's: the mask keeps `COUNT` lanes, and the load reads nothing for the others. Its own
        // eight are inside the window from no later than the second on.
        unsafe { _mm256_maskload_ps(from, _mm256_loadu_si256(WINDOW.as_ptr().add(7 - COUNT).cast())) }
    }
    /// In two pieces, since a masked store is dozens of times slower on some hosts.
    ///
    /// # Safety
    ///
    /// The host has AVX, and `to` is valid for writing `COUNT` elements, which is five to seven.
    #[inline(always)]
    unsafe fn store_part<const COUNT: usize>(to: *mut f32, value: __m256) {
        // SAFETY: the caller's.
        unsafe {
            _mm_storeu_ps(to, _mm256_castps256_ps128(value));
            let rest = _mm256_extractf128_ps::<1>(value);
            match COUNT {
                5 => _mm_store_ss(to.add(4), rest),
                6 => store_two(to.add(4), rest),
                _ => store_three(to.add(4), rest),
            }
        }
    }
    macro_rules! part_lanes {
        ($(#[$about:meta])* $name:ident, $count:literal, $mask:literal, $fused:path) => {
            lanes!($(#[$about])* $name, __m256, $count, $mask, {
                load: load_part::<$count>, store: store_part::<$count>,
                splat: _mm256_set1_ps, zero: _mm256_setzero_ps, add: _mm256_add_ps, mul: _mm256_mul_ps,
                fused: $fused, le: _mm256_cmp_ps::<_CMP_LE_OQ>, andnot: _mm256_andnot_ps,
                unordered: _mm256_cmp_ps::<_CMP_UNORD_Q>, or: _mm256_or_ps,
                movemask: _mm256_movemask_ps,
            });
        };
    }
    macro_rules! three_lanes {
        ($(#[$about:meta])* $name:ident, $fused:path) => {
            lanes!($(#[$about])* $name, __m128, 3, 0x7, {
                load: load_three, store: store_three,
                splat: _mm_set1_ps, zero: _mm_setzero_ps, add: _mm_add_ps, mul: _mm_mul_ps, fused: $fused,
                le: _mm_cmple_ps, andnot: _mm_andnot_ps, unordered: _mm_cmpunord_ps, or: _mm_or_ps,
                movemask: _mm_movemask_ps,
            });
        };
    }
    macro_rules! four_lanes {
        ($(#[$about:meta])* $name:ident, $fused:path) => {
            lanes!($(#[$about])* $name, __m128, 4, 0xF, {
                load: _mm_loadu_ps, store: _mm_storeu_ps,
                splat: _mm_set1_ps, zero: _mm_setzero_ps, add: _mm_add_ps, mul: _mm_mul_ps, fused: $fused,
                le: _mm_cmple_ps, andnot: _mm_andnot_ps, unordered: _mm_cmpunord_ps, or: _mm_or_ps,
                movemask: _mm_movemask_ps,
            });
        };
    }
    macro_rules! two_lanes {
        ($(#[$about:meta])* $name:ident, $fused:path) => {
            lanes!($(#[$about])* $name, __m128, 2, 0x3, {
                load: load_two, store: store_two,
                splat: _mm_set1_ps, zero: _mm_setzero_ps, add: _mm_add_ps, mul: _mm_mul_ps, fused: $fused,
                le: _mm_cmple_ps, andnot: _mm_andnot_ps, unordered: _mm_cmpunord_ps, or: _mm_or_ps,
                movemask: _mm_movemask_ps,
            });
        };
    }
    macro_rules! eight_lanes {
        ($(#[$about:meta])* $name:ident, $fused:path) => {
            lanes!($(#[$about])* $name, __m256, 8, 0xFF, {
                load: _mm256_loadu_ps, store: _mm256_storeu_ps,
                splat: _mm256_set1_ps, zero: _mm256_setzero_ps, add: _mm256_add_ps, mul: _mm256_mul_ps,
                fused: $fused, le: _mm256_cmp_ps::<_CMP_LE_OQ>, andnot: _mm256_andnot_ps,
                unordered: _mm256_cmp_ps::<_CMP_UNORD_Q>, or: _mm256_or_ps,
                movemask: _mm256_movemask_ps,
            });
        };
    }
    two_lanes!(
        /// Two lanes of what every x86-64 host has.
        Two,
        unfused
    );
    three_lanes!(
        /// Three lanes of what every x86-64 host has.
        Three,
        unfused
    );
    four_lanes!(
        /// Four lanes of what every x86-64 host has.
        Four,
        unfused
    );
    part_lanes!(
        /// Five lanes, with AVX2.
        Five,
        5,
        0x1F,
        unfused
    );
    part_lanes!(
        /// Six lanes, with AVX2.
        Six,
        6,
        0x3F,
        unfused
    );
    part_lanes!(
        /// Seven lanes, with AVX2.
        Seven,
        7,
        0x7F,
        unfused
    );
    part_lanes!(
        /// Five lanes, with AVX2 and FMA.
        FiveFused,
        5,
        0x1F,
        _mm256_fmadd_ps
    );
    part_lanes!(
        /// Six lanes, with AVX2 and FMA.
        SixFused,
        6,
        0x3F,
        _mm256_fmadd_ps
    );
    part_lanes!(
        /// Seven lanes, with AVX2 and FMA.
        SevenFused,
        7,
        0x7F,
        _mm256_fmadd_ps
    );
    eight_lanes!(
        /// Eight lanes, with AVX2.
        Eight,
        unfused
    );
    two_lanes!(
        /// Two lanes, with FMA.
        TwoFused,
        _mm_fmadd_ps
    );
    three_lanes!(
        /// Three lanes, with FMA.
        ThreeFused,
        _mm_fmadd_ps
    );
    four_lanes!(
        /// Four lanes, with FMA.
        FourFused,
        _mm_fmadd_ps
    );
    eight_lanes!(
        /// Eight lanes, with AVX2 and FMA.
        EightFused,
        _mm256_fmadd_ps
    );
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) mod arm {
    use super::{Element, Lanes};
    use std::arch::aarch64::{
        float32x2_t, float32x4_t, uint8x16_t, uint32x4_t, vadd_f32, vaddq_f32, vand_u32, vandq_u32, vbic_u32,
        vbicq_u32, vceq_f32, vceqq_f32, vclez_f32, vclezq_f32, vcombine_u8, vcreate_u8, vdup_n_f32, vdupq_n_f32,
        vfma_f32, vfmaq_f32, vget_low_u8, vgetq_lane_u32, vld1_u8, vld1q_u8, vmaxv_u32, vmaxvq_u32, vmul_f32,
        vmulq_f32, vmvn_u32, vmvnq_u32, vorr_u32, vorrq_u32, vreinterpret_f32_u8, vreinterpret_f32_u32,
        vreinterpret_u8_f32, vreinterpret_u32_f32, vreinterpretq_f32_u8, vreinterpretq_f32_u32, vreinterpretq_u8_f32,
        vreinterpretq_u32_f32, vreinterpretq_u32_u8, vsetq_lane_u32, vst1_u8, vst1q_u8,
    };
    /// Implements [`Lanes`] for one register type, all of whose instructions every aarch64 host has.
    macro_rules! lanes {
        ($(#[$about:meta])* $name:ident, $register:ty, $count:literal, {
            load: $load:path, store: $store:path, from_bytes: $from_bytes:path, to_bytes: $to_bytes:path,
            from_bits: $from_bits:path, to_bits: $to_bits:path, splat: $splat:path, add: $add:path, mul: $mul:path,
            fused: $fused:path, lez: $lez:path, bic: $bic:path, eq: $eq:path, and: $and:path, not: $not:path,
            or: $or:path, max: $max:path $(,)?
        }) => {
            $(#[$about])*
            #[derive(Clone, Copy)]
            pub(in crate::compute) struct $name($register);
            impl Lanes for $name {
                const COUNT: usize = $count;
                #[inline(always)]
                unsafe fn load(from: *const Element) -> Self {
                    // Bytes, so that no alignment is asked for.
                    // SAFETY: the caller's, and NEON is part of aarch64.
                    Self(unsafe { $from_bytes($load(from.cast())) })
                }
                #[inline(always)]
                unsafe fn splat(value: f32) -> Self {
                    // SAFETY: NEON is part of aarch64.
                    Self(unsafe { $splat(value) })
                }
                #[inline(always)]
                unsafe fn store(self, to: *mut Element) {
                    // SAFETY: the caller's, and NEON is part of aarch64.
                    unsafe { $store(to.cast(), $to_bytes(self.0)) };
                }
                #[inline(always)]
                fn add(self, other: Self) -> Self {
                    // SAFETY: NEON is part of aarch64.
                    Self(unsafe { $add(self.0, other.0) })
                }
                #[inline(always)]
                fn mul(self, other: Self) -> Self {
                    // SAFETY: NEON is part of aarch64.
                    Self(unsafe { $mul(self.0, other.0) })
                }
                #[inline(always)]
                fn mul_add(self, x: Self, y: Self) -> Self {
                    // SAFETY: NEON is part of aarch64.
                    Self(unsafe { $fused(y.0, self.0, x.0) })
                }
                #[inline(always)]
                fn relu(self) -> Self {
                    // NaN is not at most zero, so it is kept, as the scalar comparison keeps it.
                    // SAFETY: NEON is part of aarch64.
                    Self(unsafe { $from_bits($bic($to_bits(self.0), $lez(self.0))) })
                }
                #[inline(always)]
                fn unordered(self, other: Self) -> Self {
                    // SAFETY: NEON is part of aarch64.
                    Self(unsafe { $from_bits($not($and($eq(self.0, self.0), $eq(other.0, other.0)))) })
                }
                #[inline(always)]
                fn or(self, other: Self) -> Self {
                    // SAFETY: NEON is part of aarch64.
                    Self(unsafe { $from_bits($or($to_bits(self.0), $to_bits(other.0))) })
                }
                #[inline(always)]
                fn any(self) -> u32 {
                    // SAFETY: NEON is part of aarch64.
                    unsafe { $max($to_bits(self.0)) }
                }
            }
        };
    }
    lanes!(
        /// Two lanes.
        Two, float32x2_t, 2, {
            load: vld1_u8, store: vst1_u8, from_bytes: vreinterpret_f32_u8, to_bytes: vreinterpret_u8_f32,
            from_bits: vreinterpret_f32_u32, to_bits: vreinterpret_u32_f32, splat: vdup_n_f32, add: vadd_f32,
            mul: vmul_f32, fused: vfma_f32, lez: vclez_f32, bic: vbic_u32, eq: vceq_f32, and: vand_u32,
            not: vmvn_u32, or: vorr_u32, max: vmaxv_u32,
        }
    );
    /// Three elements in the low lanes of a register, read and written as those alone. The last lane is not
    /// any element, and what is computed there is neither stored nor looked at.
    ///
    /// # Safety
    ///
    /// `from` is valid for reading twelve bytes.
    #[inline(always)]
    unsafe fn load_three(from: *const u8) -> uint8x16_t {
        // SAFETY: the caller's, and NEON is part of aarch64.
        unsafe { vcombine_u8(vld1_u8(from), vcreate_u8(u64::from(from.add(8).cast::<u32>().read_unaligned()))) }
    }
    /// # Safety
    ///
    /// `to` is valid for writing twelve bytes.
    #[inline(always)]
    unsafe fn store_three(to: *mut u8, value: uint8x16_t) {
        // SAFETY: the caller's, and NEON is part of aarch64.
        unsafe {
            vst1_u8(to, vget_low_u8(value));
            to.add(8).cast::<u32>().write_unaligned(vgetq_lane_u32::<2>(vreinterpretq_u32_u8(value)));
        }
    }
    #[inline(always)]
    fn max_three(marks: uint32x4_t) -> u32 {
        // SAFETY: NEON is part of aarch64.
        unsafe { vmaxvq_u32(vsetq_lane_u32::<3>(0, marks)) }
    }
    lanes!(
        /// Three lanes.
        Three, float32x4_t, 3, {
            load: load_three, store: store_three, from_bytes: vreinterpretq_f32_u8, to_bytes: vreinterpretq_u8_f32,
            from_bits: vreinterpretq_f32_u32, to_bits: vreinterpretq_u32_f32, splat: vdupq_n_f32, add: vaddq_f32,
            mul: vmulq_f32, fused: vfmaq_f32, lez: vclezq_f32, bic: vbicq_u32, eq: vceqq_f32, and: vandq_u32,
            not: vmvnq_u32, or: vorrq_u32, max: max_three,
        }
    );
    lanes!(
        /// Four lanes.
        Four, float32x4_t, 4, {
            load: vld1q_u8, store: vst1q_u8, from_bytes: vreinterpretq_f32_u8, to_bytes: vreinterpretq_u8_f32,
            from_bits: vreinterpretq_f32_u32, to_bits: vreinterpretq_u32_f32, splat: vdupq_n_f32, add: vaddq_f32,
            mul: vmulq_f32, fused: vfmaq_f32, lez: vclezq_f32, bic: vbicq_u32, eq: vceqq_f32, and: vandq_u32,
            not: vmvnq_u32, or: vorrq_u32, max: vmaxvq_u32,
        }
    );
}

/// `N` lanes as `N` single ones, for a target with no vectors named here.
#[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little"))))]
#[derive(Clone, Copy)]
pub(super) struct Array<const N: usize>([One; N]);
#[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little"))))]
impl<const N: usize> Lanes for Array<N> {
    const COUNT: usize = N;
    #[inline(always)]
    unsafe fn load(from: *const Element) -> Self {
        // SAFETY: the caller's: each lane is one of the `N` elements.
        Self(std::array::from_fn(|lane| unsafe { One::load(from.add(lane)) }))
    }
    #[inline(always)]
    unsafe fn splat(value: f32) -> Self {
        Self([One(value); N])
    }
    #[inline(always)]
    unsafe fn store(self, to: *mut Element) {
        for (lane, value) in self.0.into_iter().enumerate() {
            // SAFETY: the caller's: each lane is one of the `N` elements.
            unsafe { value.store(to.add(lane)) };
        }
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self(std::array::from_fn(|lane| self.0[lane].add(other.0[lane])))
    }
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Self(std::array::from_fn(|lane| self.0[lane].mul(other.0[lane])))
    }
    #[inline(always)]
    fn mul_add(self, x: Self, y: Self) -> Self {
        Self(std::array::from_fn(|lane| self.0[lane].mul_add(x.0[lane], y.0[lane])))
    }
    #[inline(always)]
    fn relu(self) -> Self {
        Self(self.0.map(One::relu))
    }
    #[inline(always)]
    fn unordered(self, other: Self) -> Self {
        Self(std::array::from_fn(|lane| self.0[lane].unordered(other.0[lane])))
    }
    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(std::array::from_fn(|lane| self.0[lane].or(other.0[lane])))
    }
    #[inline(always)]
    fn any(self) -> u32 {
        self.0.iter().fold(0, |any, lane| any | lane.any())
    }
}
