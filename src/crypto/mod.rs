//! `dream.crypto`, the module `@dream/crypto` (feature `crypto`): authenticated encryption,
//! signatures, key agreement, key derivation and passwords for scripts, through AWS-LC, the library `@dream/tls`
//! links, and the `argon2` crate.
//!
//! The module is built to be hard to misuse. A key is a handle tied to one algorithm, never a
//! string, and leaves only through `exportSecret`. `seal` makes its own nonce. `open` gives `nil`
//! and `verify` gives `false`, with no reason, so a failure tells an attacker nothing. A misuse (an
//! unknown algorithm, an unusable key) raises, and no error quotes a key.
//!
//! New keys sign with ML-DSA-87, ECDSA P-384 or RSA of 3072 bits or more, after the December 2026
//! advisories on classical cryptanalysis. Verification also accepts what other systems already sign
//! with. There is no key storage here: that is the host's.

mod aead;
mod agreement;
mod hybrid;
mod kdf;
mod password;
mod provider;
mod signature;
#[cfg(test)]
mod vectors;

use std::cell::Cell;
use std::ffi::c_int;
use std::rc::Rc;

use zeroize::Zeroizing;

use crate::bind::{Call, Return};
use crate::convert::{BytesView, FromView, Push, new_buffer};
use crate::error::{Error, Result};
use crate::extension::{Extension, ExtensionDescriptor, InstallContext};
use crate::stack::{Scope, ValueView};

pub use aead::Key;
pub use agreement::{AgreementKey, AgreementPublicKey, SharedSecret};
pub use signature::{SigningKey, VerifyingKey};

/// The extension's ID.
pub const EXTENSION_ID: &str = "dream.crypto";
/// The module path.
pub const MODULE: &str = "@dream/crypto";

/// The most bytes a key may have when it is imported.
pub const MAX_KEY_BYTES: usize = 64 << 10;

/// The `dream.crypto` extension. It needs no capability: it reaches nothing outside the runtime.
#[derive(Clone, Copy, Debug)]
pub struct CryptoExtension {
    max_keys: u32,
    max_password_memory: usize,
}

impl CryptoExtension {
    /// With at most 4096 key handles alive per runtime, and 256 MiB for one password.
    pub fn new() -> CryptoExtension {
        CryptoExtension { max_keys: 4096, max_password_memory: 256 << 20 }
    }

    /// At most `max` key handles alive per runtime at once (1 to 1048576, default 4096); a
    /// collected one does not count. A handle holds its key in native memory the VM's memory limit
    /// does not see, from a few hundred bytes to about 20 KiB.
    #[must_use]
    pub fn max_keys(mut self, max: u32) -> CryptoExtension {
        self.max_keys = max.clamp(1, 1 << 20);
        self
    }

    /// At most `bytes` of native memory for one password call (default 256 MiB), or the runtime's
    /// own memory limit when that is smaller. Argon2 needs memory to resist guessing: below 64 MiB
    /// the default parameters are refused, and below 19 MiB every new hash is. It also bounds the
    /// time one call takes, which may fill that much memory 16 times.
    #[must_use]
    pub fn max_password_memory(mut self, bytes: usize) -> CryptoExtension {
        self.max_password_memory = bytes;
        self
    }
}

impl Default for CryptoExtension {
    fn default() -> Self {
        CryptoExtension::new()
    }
}

impl Extension for CryptoExtension {
    fn id(&self) -> &'static str {
        EXTENSION_ID
    }

    fn describe(&self, d: &mut ExtensionDescriptor) -> Result<()> {
        d.module(MODULE).doc(
            "Authenticated encryption, signatures, key agreement, key derivation and passwords, with keys as handles.",
        );
        aead::describe(d);
        signature::describe(d);
        kdf::describe(d);
        password::describe(d);
        agreement::describe(d);
        Ok(())
    }

    fn install(&self, cx: &mut InstallContext<'_>) -> Result<()> {
        let keys = Keys { alive: Rc::new(Cell::new(0)), max: self.max_keys };
        let module = cx.module(MODULE)?;
        aead::install(module, &keys)?;
        signature::install(module, &keys)?;
        kdf::install(module, &keys)?;
        password::install(module, &keys, self.max_password_memory)?;
        agreement::install(module, &keys)?;
        Ok(())
    }
}

/// A runtime's count of live key handles.
#[derive(Clone)]
struct Keys {
    alive: Rc<Cell<u32>>,
    max: u32,
}

impl Keys {
    /// A place for one more handle. Handles have no `close`, so one a script dropped waits for the
    /// collector: at the maximum a full collection runs first.
    fn place(&self, call: &Call<'_>, what: &str) -> Result<Place> {
        if self.alive.get() >= self.max {
            call.collect_garbage();
        }
        if self.alive.get() >= self.max {
            return Err(Error::runtime(format!(
                "{what}: {} keys are alive in this runtime, its maximum; reuse one",
                self.max
            )));
        }
        self.alive.set(self.alive.get() + 1);
        Ok(Place(self.clone()))
    }
}

/// One place in [`Keys`], given back when its handle is collected.
struct Place(Keys);

impl Place {
    /// The count this place is in, for a handle that makes another.
    fn keys(&self) -> &Keys {
        &self.0
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        self.0.alive.set(self.0.alive.get() - 1);
    }
}

/// Secret bytes for a script: a new `buffer`, and this copy wiped. The buffer is the script's to
/// overwrite.
struct SecretBuffer(Zeroizing<Vec<u8>>);

impl Push for SecretBuffer {
    fn push_into<'s, S: Scope>(&self, scope: &'s S) -> Result<ValueView<'s>> {
        let mut buffer = new_buffer(scope, self.0.len())?;
        // SAFETY: the buffer was created by this call and no other view of it exists yet.
        unsafe { buffer.bytes_mut_unchecked() }.copy_from_slice(&self.0);
        Ok(scope.top_value())
    }
}

impl Return for SecretBuffer {
    fn push_results(self, call: &Call<'_>) -> Result<c_int> {
        Push::push_only(&self, call)?;
        Ok(1)
    }
}

/// The bytes of a view for the duration of a call that never touches Lua.
///
/// # Safety
///
/// The caller neither calls into Lua nor writes any buffer while the slice lives.
#[inline]
unsafe fn bytes<'a>(view: &'a BytesView<'a>) -> &'a [u8] {
    // SAFETY: forwarded contract.
    unsafe { view.bytes_unchecked() }
}

/// The bytes of an optional view, empty when absent.
///
/// # Safety
///
/// As [`bytes`].
#[inline]
unsafe fn optional_bytes<'a>(view: Option<&'a BytesView<'a>>) -> &'a [u8] {
    // SAFETY: forwarded contract.
    view.map_or(&[], |view| unsafe { bytes(view) })
}

/// An option's bytes, copied into a buffer wiped when it drops.
fn option_bytes(view: ValueView<'_>) -> Result<Zeroizing<Vec<u8>>> {
    let view = BytesView::from_view(view)?;
    // SAFETY: copied at once, with no call into Lua while the slice lives.
    Ok(Zeroizing::new(unsafe { bytes(&view) }.to_vec()))
}

/// Refuses a key too long to be one, before it is parsed.
fn check_key_length(what: &str, length: usize) -> Result<()> {
    if length > MAX_KEY_BYTES {
        return Err(Error::runtime(format!("{what}: a key of {length} bytes is more than {MAX_KEY_BYTES}")));
    }
    Ok(())
}
